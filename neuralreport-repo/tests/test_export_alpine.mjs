import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import test from "node:test";

import { fetchExportAlpine } from "../neuralreport/static/export_alpine.js";

function pin(text) {
  return {
    url: `data:text/plain,${encodeURIComponent(text)}`,
    integrity: `sha256-${createHash("sha256").update(text).digest("base64")}`,
  };
}

test("export embeds the verified script and notice and rejects changes to either", async () => {
  const config = { script: pin('void "</script>";'), license: pin("Example notice\n") };
  assert.equal(await fetchExportAlpine(config), '/*!\nExample notice\n*/\nvoid "<\\/script>";');
  for (const [key, label] of [["script", "Alpine.js"], ["license", "the Alpine.js MIT notice"]]) {
    await assert.rejects(
      fetchExportAlpine({ ...config, [key]: { ...config[key], url: "data:text/plain,changed" } }),
      { message: `Could not download or verify ${label}. Check access to data:text/plain,changed and retry.` },
    );
  }
});
