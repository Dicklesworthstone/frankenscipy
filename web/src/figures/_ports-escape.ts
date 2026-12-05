/** HTML escaping for text the figures place in markup (layout.ts's escape is build-time only). */
export const escape = (s: string) =>
  s.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");
