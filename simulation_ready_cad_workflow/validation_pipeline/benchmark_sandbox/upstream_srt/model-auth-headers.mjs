// Harness strict model authentication policy for pinned SRT 0.0.77.
export const MODEL_AUTH_POLICY = 'strict-model-auth-headers-v1';

/** Keep SRT's canonical-destination host check behind an exact header gate. */
export function createModelAuthHeaders(injectHeaders) {
  const wholeMaskedValues = new Set();
  return {
    getPolicy: () => MODEL_AUTH_POLICY,
    registerMaskedEnv(setEnvVars) {
      wholeMaskedValues.clear();
      for (const value of Object.values(setEnvVars)) {
        if (typeof value === 'string' && value.length > 0)
          wholeMaskedValues.add(value);
      }
    },
    clear: () => wholeMaskedValues.clear(),
    mutateHeaders(headers, destHost) {
      for (const [name, value] of Object.entries(headers)) {
        // Arrays, fragments, other auth schemes and arbitrary headers stay fake.
        if (typeof value !== 'string') continue;
        const lowerName = name.toLowerCase();
        const credential = lowerName === 'authorization' && value.startsWith('Bearer ')
          ? value.slice(7)
          : lowerName === 'x-api-key' ? value : undefined;
        if (typeof credential !== 'string' || !/^[A-Za-z0-9._~+/-]+=*$/.test(credential) ||
            !wholeMaskedValues.has(credential)) continue;
        // Never give the stock substring injector any other request headers.
        const isolated = { [name]: value };
        injectHeaders(isolated, destHost);
        headers[name] = isolated[name];
      }
    },
    // The stock body pipeline keeps its original byte stream for an empty set.
    getBodySubstitutions: () => [],
  };
}
