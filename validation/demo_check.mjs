const docs = new URL("../docs/", import.meta.url);

async function kernelResults() {
  await import(new URL("quadrature-rules.js", docs));
  await import(new URL("gaussian-window.js", docs));
  const kernel = globalThis.GaussianWindow;
  let input = "";
  for await (const chunk of process.stdin) input += chunk;
  const requests = JSON.parse(input);
  const replies = requests.map(({ mode, a, second, options }) => {
    try {
      const result = mode === "width"
        ? kernel.windowMomentsFromWidth(a, second, options)
        : kernel.windowMoments(a, second, options);
      return { result };
    } catch (error) {
      return { error: error.message };
    }
  });
  const encodeNumber = (_, value) => {
    if (typeof value === "number" && !Number.isFinite(value)) return String(value);
    return value;
  };
  console.log(JSON.stringify({ node: process.version, replies }, encodeNumber));
}

if (process.argv.length !== 2) throw new Error("Usage: node validation/demo_check.mjs < requests.json");
await kernelResults();
