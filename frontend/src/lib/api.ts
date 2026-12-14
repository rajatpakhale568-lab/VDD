export const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

export function tokenHeaders(): HeadersInit {
  if (typeof window === "undefined") return {};
  const token = localStorage.getItem("vdd_access");
  return token ? { Authorization: `Bearer ${token}` } : {};
}

export async function api<T>(path: string, options: RequestInit = {}): Promise<T> {
  const headers = new Headers(options.headers);
  const auth = tokenHeaders();
  Object.entries(auth).forEach(([key, value]) => headers.set(key, value));
  const response = await fetch(`${API_URL}${path}`, { ...options, headers });
  if (!response.ok) {
    let detail = "Request failed";
    try {
      const body = await response.json();
      detail = body.detail || detail;
    } catch {}
    if (response.status === 401 && typeof window !== "undefined") {
      localStorage.removeItem("vdd_access");
    }
    throw new Error(detail);
  }
  return response.json() as Promise<T>;
}
