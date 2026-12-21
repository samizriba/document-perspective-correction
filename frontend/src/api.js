async function call(path, options) {
  const res = await fetch(path, options)
  if (!res.ok) {
    let msg = `Erreur ${res.status}`
    try { msg = (await res.json()).detail || msg } catch { /* réponse non JSON */ }
    throw new Error(msg)
  }
  return res.json()
}

export const api = {
  dataset: () => call('/api/dataset'),
  evaluation: () => call('/api/evaluation'),
  process: (body) => call('/api/process', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  }),
  thumb: (rel, h = 240) => `/api/thumb/${rel}?h=${h}`,
  scan: (name) => `/api/scan/${encodeURIComponent(name)}`,
}

export const CLASS_LABELS = {
  bois: 'Bois',
  bureau_sombre: 'Bureau sombre',
  tissu: 'Tissu',
  bureau_clair: 'Bureau clair',
  encombre: 'Encombré',
}

export const fmtPct = (v, d = 1) => (v == null ? '—' : `${(v * 100).toFixed(d)} %`)
