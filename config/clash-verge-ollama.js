// Clash Verge Rev subscription script for Mihomo's fake-IP blacklist mode.
function main(config) {
  const dns = config.dns;
  if (!dns || dns["enhanced-mode"] !== "fake-ip" ||
      (dns["fake-ip-filter-mode"] || "blacklist") !== "blacklist") {
    return config;
  }

  const filters = dns["fake-ip-filter"] || [];
  const hosts = [
    "registry.ollama.ai",
    "dd20bb891979d25aebc8bec07b2b3bbc.r2.cloudflarestorage.com",
  ];
  for (const host of hosts) {
    if (!filters.includes(host)) filters.push(host);
  }
  dns["fake-ip-filter"] = filters;
  return config;
}
