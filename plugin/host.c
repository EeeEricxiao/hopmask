/* An independent C11 host. Only the published CLAP headers cross the ABI.
 *   host /absolute/path/to/HopMask.clap          run the integration tests
 *   host /absolute/path/to/HopMask.clap 44100    f32le stdin -> f32le stdout
 *   host /absolute/path/to/HopMask.clap bench    callback timings in CSV
 * No audio device, graphical interface or installed plug-in directory is used.
 */
#define _POSIX_C_SOURCE 200809L
#define CLAP_EXPORT
#include <clap/clap.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#else
#include <dlfcn.h>
#include <time.h>
#endif

#define REQUIRE(c)                                                                                 \
    do {                                                                                           \
        if (!(c)) {                                                                                \
            fprintf(stderr, "host.c:%d failed: %s\n", __LINE__, #c);                               \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

#define LENGTH(a) (sizeof(a) / sizeof((a)[0]))
enum { MIX = 1, BYPASS = 2, SAMPLES = 16481, MAX_BLOCK = 2048 };

static unsigned changes;
static unsigned rescans;

static void CLAP_ABI changed(const clap_host_t *host) {
    (void)host;
    ++changes;
}

static void CLAP_ABI rescan(const clap_host_t *host, clap_param_rescan_flags flags) {
    (void)host;
    REQUIRE(flags == CLAP_PARAM_RESCAN_VALUES);
    ++rescans;
}

static void CLAP_ABI ignore(const clap_host_t *host) { (void)host; }

static void CLAP_ABI clear_param(const clap_host_t *host, clap_id id,
                                 clap_param_clear_flags flags) {
    (void)host;
    (void)id;
    (void)flags;
}

static const void *CLAP_ABI extension(const clap_host_t *host, const char *id) {
    (void)host;
    static const clap_host_latency_t latency = {changed};
    static const clap_host_params_t params = {rescan, clear_param, ignore};
    if (!strcmp(id, CLAP_EXT_LATENCY))
        return &latency;
    if (!strcmp(id, CLAP_EXT_PARAMS))
        return &params;
    return NULL;
}

static const clap_host_t host = {CLAP_VERSION_INIT,
                                 NULL,
                                 "HopMask Test Host",
                                 "EeeEricxiao",
                                 "https://github.com/EeeEricxiao/hopmask",
                                 "0.1.0",
                                 extension,
                                 ignore,
                                 ignore,
                                 ignore};

typedef struct {
    const clap_plugin_t *plugin;
    const clap_plugin_latency_t *latency;
    const clap_plugin_tail_t *tail;
    const clap_plugin_params_t *params;
    const clap_plugin_state_t *state;
} Effect;

static Effect create(const clap_plugin_entry_t *entry, const char *path) {
    REQUIRE(entry && clap_version_is_compatible(entry->clap_version));
    REQUIRE(entry->init(path));
    REQUIRE(!entry->get_factory("unknown"));
    const clap_plugin_factory_t *factory = entry->get_factory(CLAP_PLUGIN_FACTORY_ID);
    REQUIRE(factory && factory->get_plugin_count(factory) == 1);
    REQUIRE(!factory->get_plugin_descriptor(factory, 1));
    const clap_plugin_descriptor_t *desc = factory->get_plugin_descriptor(factory, 0);
    REQUIRE(desc && !strcmp(desc->id, "io.github.eeeericxiao.hopmask"));
    REQUIRE(!factory->create_plugin(factory, &host, "unknown"));
    const clap_plugin_t *p = factory->create_plugin(factory, &host, desc->id);
    REQUIRE(p && p->init(p));
    REQUIRE(!p->get_extension(p, "unknown"));
    const clap_plugin_audio_ports_t *ports = p->get_extension(p, CLAP_EXT_AUDIO_PORTS);
    REQUIRE(ports);
    for (int input = 0; input <= 1; ++input) {
        clap_audio_port_info_t port;
        REQUIRE(ports->count(p, input != 0) == 1);
        REQUIRE(!ports->get(p, 1, input != 0, &port));
        REQUIRE(ports->get(p, 0, input != 0, &port));
        REQUIRE(port.channel_count == 1 && !strcmp(port.port_type, CLAP_PORT_MONO));
        REQUIRE(port.id == 0 && port.in_place_pair == 0);
    }
    Effect e = {p, p->get_extension(p, CLAP_EXT_LATENCY), p->get_extension(p, CLAP_EXT_TAIL),
                p->get_extension(p, CLAP_EXT_PARAMS), p->get_extension(p, CLAP_EXT_STATE)};
    REQUIRE(e.latency && e.params && e.state && e.tail);
    return e;
}

typedef struct {
    uint32_t n;
    clap_event_param_value_t items[4];
} Events;

static void add(Events *events, uint32_t time, clap_id id, double value) {
    REQUIRE(events->n < LENGTH(events->items));
    clap_event_param_value_t *v = &events->items[events->n++];
    v->header.size = sizeof(*v);
    v->header.space_id = CLAP_CORE_EVENT_SPACE_ID;
    v->header.type = CLAP_EVENT_PARAM_VALUE;
    v->header.time = time;
    v->param_id = id;
    v->value = value;
    v->note_id = v->port_index = v->channel = v->key = -1;
}

static uint32_t CLAP_ABI count(const clap_input_events_t *list) { return ((Events *)list->ctx)->n; }

static const clap_event_header_t *CLAP_ABI get(const clap_input_events_t *list, uint32_t i) {
    const Events *events = list->ctx;
    REQUIRE(i < events->n);
    return &events->items[i].header;
}

static bool CLAP_ABI push(const clap_output_events_t *list, const clap_event_header_t *event) {
    (void)list;
    (void)event;
    return false;
}

static const clap_output_events_t output_events = {NULL, push};

static void set(Effect e, double mix, double bypass) {
    Events values = {0};
    add(&values, 0, MIX, mix);
    add(&values, 0, BYPASS, bypass);
    const clap_input_events_t events = {&values, count, get};
    e.params->flush(e.plugin, &events, &output_events);
}

typedef struct {
    unsigned char bytes[64];
    size_t limit;
    size_t pos;
} Bytes;

static int64_t CLAP_ABI write_state(const clap_ostream_t *stream, const void *data, uint64_t n) {
    Bytes *s = stream->ctx;
    if (n > 3)
        n = 3;
    if (n > s->limit - s->pos)
        return -1;
    memcpy(s->bytes + s->pos, data, (size_t)n);
    s->pos += (size_t)n;
    return (int64_t)n;
}

static int64_t CLAP_ABI read_state(const clap_istream_t *stream, void *data, uint64_t n) {
    Bytes *s = stream->ctx;
    if (n > 2)
        n = 2;
    if (n > s->limit - s->pos)
        n = s->limit - s->pos;
    memcpy(data, s->bytes + s->pos, (size_t)n);
    s->pos += (size_t)n;
    return (int64_t)n;
}

static void check_state(Effect e) {
    const clap_plugin_t *p = e.plugin;
    REQUIRE(e.params->count(p) == 2);
    double v = 0.;
    for (uint32_t i = 0; i < 2; ++i) {
        clap_param_info_t info;
        REQUIRE(e.params->get_info(p, i, &info));
        REQUIRE(info.id == i + 1 && info.flags & CLAP_PARAM_IS_AUTOMATABLE);
        REQUIRE(e.params->get_value(p, info.id, &v) && v == info.default_value);
    }
    char text[32];
    REQUIRE(e.params->value_to_text(p, MIX, 37.5, text, sizeof(text)));
    REQUIRE(e.params->text_to_value(p, MIX, text, &v) && v == 37.5);
    REQUIRE(!e.params->text_to_value(p, MIX, "nan%", &v));
    REQUIRE(!e.params->text_to_value(p, MIX, "101", &v));
    REQUIRE(!e.params->value_to_text(p, MIX, 70., text, 1));
    Bytes b = {0};
    clap_ostream_t save = {&b, write_state};
    clap_istream_t load = {&b, read_state};
    set(e, 37.5, 1.);
    REQUIRE(!e.state->save(p, &save));
    b.limit = sizeof(b.bytes);
    REQUIRE(e.state->save(p, &save) && b.pos == 12);
    set(e, 15., 0.);
    for (size_t limit = 0; limit < 12; ++limit) {
        b.pos = 0;
        b.limit = limit;
        REQUIRE(!e.state->load(p, &load));
        REQUIRE(e.params->get_value(p, MIX, &v) && v == 15.);
    }
    b.pos = 0;
    b.limit = 12;
    b.bytes[0] ^= 1;
    REQUIRE(!e.state->load(p, &load));
    b.bytes[0] ^= 1;
    b.pos = 0;
    REQUIRE(!rescans && e.state->load(p, &load) && rescans == 1);
    REQUIRE(e.params->get_value(p, MIX, &v) && v == 37.5);
    REQUIRE(e.params->get_value(p, BYPASS, &v) && v == 1.);
    set(e, 100., 0.);
}

static void block(Effect e, float *in, float *out, uint32_t n, Events *values) {
    clap_audio_buffer_t input = {&in, NULL, 1, 0, 0};
    clap_audio_buffer_t output = {&out, NULL, 1, 0, 1};
    clap_input_events_t events = {values, count, get};
    clap_process_t proc = {0};
    proc.steady_time = -1;
    proc.frames_count = n;
    proc.audio_inputs = &input;
    proc.audio_outputs = &output;
    proc.audio_inputs_count = proc.audio_outputs_count = 1;
    proc.in_events = &events;
    proc.out_events = &output_events;
    REQUIRE(e.plugin->process(e.plugin, &proc) == CLAP_PROCESS_TAIL);
    REQUIRE(output.constant_mask == 0);
    for (uint32_t i = 0; i < n; ++i)
        REQUIRE(isfinite(out[i]));
}
/* Test two automation transitions within a data block. Rendering a second
 * time with different callback boundaries must give the same result. */
static void render(Effect e, float *x, float *y, bool inplace, bool automation) {
    static const uint32_t sizes[] = {1, 31, 2, 17, 511, 128, 997, 160, 1024};
    const uint32_t off = 8929, on = 11263;
    e.plugin->reset(e.plugin);
    for (uint32_t i = 0, j = 0; i < SAMPLES; ++j) {
        uint32_t n = inplace ? sizes[j % LENGTH(sizes)] : MAX_BLOCK;
        if (n > SAMPLES - i)
            n = SAMPLES - i;
        Events events = {0};
        if (automation) {
            if (i <= off && off < i + n)
                add(&events, off - i, BYPASS, 1.);
            if (i <= on && on < i + n)
                add(&events, on - i, BYPASS, 0.);
        }
        if (inplace)
            memcpy(y + i, x + i, n * sizeof(float));
        block(e, inplace ? y + i : x + i, y + i, n, &events);
        i += n;
    }
}

static void check_audio(Effect e) {
    static const uint32_t rates[] = {8000,  11025, 16000, 22050, 24000,  32000,
                                     44100, 48000, 88200, 96000, 176400, 192000};
    static const uint32_t delays[] = {256,  305,  256,  530,  576,  768,
                                      1059, 1152, 2117, 2304, 4234, 4608};
    static float x[SAMPLES], a[SAMPLES], b[SAMPLES], dry[SAMPLES], wet[SAMPLES];
    const clap_plugin_t *p = e.plugin;
    for (uint32_t i = 0; i < SAMPLES; ++i) {
        x[i] = (float)(0.31 * sin(i * 0.037) + 0.20 * sin(i * 0.219) + 0.1 * cos(i * 0.71));
    }
    REQUIRE(!p->activate(p, 0., 1, MAX_BLOCK));
    for (uint32_t r = 0; r < LENGTH(rates); ++r) {
        const uint32_t rate = rates[r], delay = delays[r];
        REQUIRE(p->activate(p, rate, 1, MAX_BLOCK));
        REQUIRE(changes == r + 1 && e.latency->get(p) == delay);
        REQUIRE(e.tail->get(p) >= delay && e.tail->get(p) <= rate / 5);
        REQUIRE(p->start_processing(p));
        set(e, 100., 0.);
        render(e, x, wet, false, false);
        render(e, x, a, true, false);
        REQUIRE(!memcmp(wet, a, sizeof(wet)));
        set(e, 100., 1.);
        render(e, x, dry, true, false);
        for (uint32_t i = 0; i < SAMPLES; ++i) {
            REQUIRE(dry[i] == (i < delay ? 0.f : x[i - delay]));
        }
        REQUIRE(memcmp(dry, wet, sizeof(dry)));
        set(e, 100., 0.);
        render(e, x, a, false, true);
        render(e, x, b, true, true);
        REQUIRE(!memcmp(a, b, sizeof(a)));
        REQUIRE(!memcmp(a, wet, 8929 * sizeof(float)));
        REQUIRE(!memcmp(a + 10000, dry + 10000, 1250 * sizeof(float)));
        REQUIRE(!memcmp(a + 12300, wet + 12300, (SAMPLES - 12300) * sizeof(float)));
        set(e, 25., 0.);
        render(e, x, a, false, false);
        for (uint32_t i = 0; i < SAMPLES; ++i) {
            REQUIRE(fabsf(a[i] - (0.75f * dry[i] + 0.25f * wet[i])) < 1e-6f);
        }
        p->stop_processing(p);
        p->deactivate(p);
    }
    puts(
        "CLAP C host: 12 rates, exact latency, reset, in-place, mix, bypass, automation, state OK");
}

/* Render a finite buffer without trimming the plugin delay. The caller
 * supplies any post-roll silence and handles latency compensation. */
static void pipe_audio(Effect e, double rate) {
    REQUIRE(e.plugin->activate(e.plugin, rate, 1, MAX_BLOCK));
    fprintf(stderr, "%u %u\n", e.latency->get(e.plugin), e.tail->get(e.plugin));
    REQUIRE(e.plugin->start_processing(e.plugin));
    float buffer[MAX_BLOCK];
    Events empty = {0};
    for (unsigned j = 1;; ++j) {
        size_t n = fread(buffer, sizeof(float), 1 + (j * 157u) % MAX_BLOCK, stdin);
        if (!n)
            break;
        block(e, buffer, buffer, (uint32_t)n, &empty);
        REQUIRE(fwrite(buffer, sizeof(float), n, stdout) == n);
    }
    REQUIRE(!ferror(stdin) && fflush(stdout) == 0);
    e.plugin->stop_processing(e.plugin);
    e.plugin->deactivate(e.plugin);
}

static double now_us(void) {
#ifdef _WIN32
    LARGE_INTEGER value;
    static LARGE_INTEGER frequency;
    if (!frequency.QuadPart)
        REQUIRE(QueryPerformanceFrequency(&frequency));
    REQUIRE(QueryPerformanceCounter(&value));
    return 1e6 * (double)value.QuadPart / (double)frequency.QuadPart;
#else
    struct timespec t;
    REQUIRE(clock_gettime(CLOCK_MONOTONIC, &t) == 0);
    return 1e6 * (double)t.tv_sec + 1e-3 * (double)t.tv_nsec;
#endif
}

static void bench(Effect e) {
    static const uint32_t cases[][2] = {{16000, 128}, {44100, 128}, {48000, 32},  {48000, 64},
                                        {48000, 128}, {48000, 256}, {48000, 512}, {96000, 128}};
    enum { WARMUP = 1024, CALLS = 10000 };
    static double elapsed[CALLS];
    static float input[65536 + MAX_BLOCK], out[MAX_BLOCK];
    Events values = {0};
    for (size_t i = 0; i < LENGTH(input); ++i) {
        double t = (double)i;
        input[i] = (float)(0.33 * sin(0.013 * t) + 0.07 * cos(0.039 * t) + 0.017 * sin(0.921 * t));
    }
    puts("rate,frames,us");
    for (size_t c = 0; c < LENGTH(cases); ++c) {
        uint32_t rate = cases[c][0], n = cases[c][1];
        REQUIRE(e.plugin->activate(e.plugin, rate, n, n));
        REQUIRE(e.plugin->start_processing(e.plugin));
        for (uint32_t i = 0; i < WARMUP + CALLS; ++i) {
            float *in = input + ((i * n) % 65536);
            double start = now_us();
            block(e, in, out, n, &values);
            double stop = now_us();
            if (i >= WARMUP)
                elapsed[i - WARMUP] = stop - start;
        }
        e.plugin->stop_processing(e.plugin);
        e.plugin->deactivate(e.plugin);
        for (size_t i = 0; i < CALLS; ++i)
            printf("%u,%u,%.3f\n", rate, n, elapsed[i]);
    }
}

#ifdef _WIN32
int wmain(int argc, wchar_t **argv) {
    REQUIRE(argc == 2 || argc == 3);
    REQUIRE(_setmode(_fileno(stdout), _O_BINARY) != -1);
    REQUIRE(_setmode(_fileno(stdin), _O_BINARY) != -1);
    HMODULE lib = LoadLibraryW(argv[1]);
    REQUIRE(lib);
    const clap_plugin_entry_t *entry =
        (const clap_plugin_entry_t *)(uintptr_t)GetProcAddress(lib, "clap_entry");
    static char path[32768];
    REQUIRE(WideCharToMultiByte(CP_UTF8, 0, argv[1], -1, path, sizeof(path), NULL, NULL));
    double rate = argc == 3 ? wcstod(argv[2], NULL) : 0.;
    bool timing = argc == 3 && !wcscmp(argv[2], L"bench");
#else
int main(int argc, char **argv) {
    REQUIRE(argc == 2 || argc == 3);
    const char *path = argv[1];
    void *lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!lib)
        fprintf(stderr, "%s\n", dlerror());
    REQUIRE(lib);
    const clap_plugin_entry_t *entry = dlsym(lib, "clap_entry");
#ifdef __APPLE__
    // dlopen receives the Mach-O file. CLAP init receives its outer bundle.
    char bundle[4096];
    const char *contents = strstr(path, ".clap/Contents/MacOS/");
    if (contents) {
        size_t n = (size_t)(contents - path) + strlen(".clap");
        REQUIRE(n < sizeof(bundle));
        memcpy(bundle, path, n);
        bundle[n] = 0;
        path = bundle;
    }
#endif
    double rate = argc == 3 ? strtod(argv[2], NULL) : 0.;
    bool timing = argc == 3 && !strcmp(argv[2], "bench");
#endif
    Effect e = create(entry, path);
    if (timing) {
        bench(e);
    } else if (argc == 3) {
        pipe_audio(e, rate);
    } else {
        check_state(e);
        check_audio(e);
    }
    e.plugin->destroy(e.plugin);
    entry->deinit();
#ifdef _WIN32
    REQUIRE(FreeLibrary(lib));
#else
    REQUIRE(dlclose(lib) == 0);
#endif
    return 0;
}
