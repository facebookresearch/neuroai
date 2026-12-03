async function fetchVerified({ url, integrity }, label) {
  try {
    const response = await fetch(url, {
      integrity,
      credentials: "omit",
      redirect: "error",
      signal: AbortSignal.timeout(10000),
    });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return await response.text();
  } catch (error) {
    throw new Error(`Could not download or verify ${label}. Check access to ${url} and retry.`, { cause: error });
  }
}

export async function fetchExportAlpine({ script, license }) {
  const [source, notice] = await Promise.all([
    fetchVerified(script, "Alpine.js"),
    fetchVerified(license, "the Alpine.js MIT notice"),
  ]);
  return `/*!\n${notice}*/\n${source}`.replace(/<\/script/gi, (match) => match.replace("/", "\\/"));
}
