const paths = {
  play: "M7 4.7a1 1 0 0 1 1.5-.9l12 7.3a1 1 0 0 1 0 1.8l-12 7.3A1 1 0 0 1 7 19.3Z",
  pause: "M6 5h4v14H6zM14 5h4v14h-4z",
  arrow: "M5 19 19 5M6 5h13v13",
  close: "M6 6l12 12M18 6 6 18",
  folder:
    "M3 8V5a1 1 0 0 1 1-1h5l3 3h7a2 2 0 0 1 2 2v1M2 10h20l-2 9a1 1 0 0 1-1 .8H5a1 1 0 0 1-1-.8Z",
  radio:
    "M9 9a4.3 4.3 0 0 0 0 6M15 9a4.3 4.3 0 0 1 0 6M5.5 5.5a9 9 0 0 0 0 13M18.5 5.5a9 9 0 0 1 0 13M12 11v2",
  mic: "M9 5a3 3 0 0 1 6 0v6a3 3 0 0 1-6 0ZM5 10a7 7 0 1 0 14 0M12 17v4m-3 0h6",
  info: "M21.5 12a9.5 9.5 0 1 1-19 0 9.5 9.5 0 1 1 19 0ZM12 11v5M12 7.4v.4",
  loop: "M5 7h12a4 4 0 0 1 4 4v2M8 4 5 7l3 3M19 17H7a4 4 0 0 1-4-4v-2M16 14l3 3-3 3",
  save: "M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",
  audio: "M4 3h10l6 6v12H4ZM14 3v6h6M8 13v2m4-4v6m4-4v2",
  bars: "M2 10v4m4-8v12m4-15v18m4-13v8m4-11v14m4-10v6",
  bus: "M5 5q0-2 7-2t7 2v13H5ZM5 12h14M5 7h14M8 15v.1m8-.1v.1M7 18v3m10-3v3M2 8v3m20-3v3",
  cafe: "M4 9h13v5a6 6 0 0 1-6 6h-1a6 6 0 0 1-6-6zm13 1h2a3 3 0 1 1 0 6h-2M7 3v2m4-2v2m4-2v2M3 21h15",
  living: "M3 11l9-8 9 8m-16-1v10h14V10M10 20v-6h4v6",
  office: "M4 21V4h11v17m0-12h5v12M2 21h20M8 8h.2m3.6 0h.2M8 12h.2m3.6 0h.2M8 16h.2m3.6 0h.2",
  psquare: "M3 17h18v-4H3Zm3 0v4m12-4v4M5 13V8h14v5M3 4h5M5 4v4m14-4v4m-3-4h5",
};
export function icon(name) {
  return (
    '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="' +
    (paths[name] || paths.bars) +
    '"/></svg>'
  );
}
