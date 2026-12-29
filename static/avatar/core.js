// Nous core.js の最小シム（aizuchi-voice 用）。
// avatar-stage.js は apiToken() と get(url) だけを使う。
export function apiToken() {
  return "";
}

export async function get(url) {
  const res = await fetch(url);
  return { ok: res.ok, data: await res.json() };
}
