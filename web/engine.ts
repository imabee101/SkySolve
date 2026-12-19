export function engine(w: any) {
  return function run(header: object, pixels = new Uint8Array(0) as Uint8Array) {
    const h = new TextEncoder().encode(JSON.stringify(header));
    const p = w.buffer(h.length + pixels.length);
    const v = new Uint8Array(w.memory.buffer, p, h.length + pixels.length);
    v.set(h);
    v.set(pixels, h.length);
    const addr = w.process(h.length);
    const obj = JSON.parse(new TextDecoder().decode(new Uint8Array(w.memory.buffer, addr, w.size())));
    if (obj.error) throw Error(obj.error);
    return obj;
  };
}
