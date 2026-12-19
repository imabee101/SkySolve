export interface SessionUser {
  sub: string;
  username: string;
  role: "admin" | "contributor";
  scopes: string[];
}

export async function fetchSessionUser(): Promise<SessionUser | null> {
  try {
    const res = await fetch("/api/auth/session", {
      credentials: "same-origin",
      headers: { Accept: "application/json" },
    });
    if (!res.ok) return null;
    const data = await res.json();
    if (data?.authenticated && data?.user) {
      return data.user as SessionUser;
    }
  } catch {}
  return null;
}

export async function signInWithCredentials(
  username: string,
  password: string,
): Promise<SessionUser> {
  const res = await fetch("/api/auth/login", {
    method: "POST",
    credentials: "same-origin",
    headers: {
      "Content-Type": "application/json",
      Accept: "application/json",
    },
    body: JSON.stringify({ username: username.trim(), password }),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok || !data?.authenticated || !data?.user) {
    throw new Error(data?.error_description || "Invalid username or password.");
  }
  return data.user as SessionUser;
}

export async function signOutSession(): Promise<void> {
  try {
    await fetch("/api/auth/logout", {
      method: "POST",
      credentials: "same-origin",
    });
  } catch {}
}

/**
 * Fallback for `<dialog closedby="any">` on browsers (such as Safari) that do not yet
 * support declarative light-dismiss natively.
 */
export function installDialogLightDismissFallback(
  root: ParentNode = document,
): void {
  if ("closedBy" in HTMLDialogElement.prototype) return;
  for (const dialog of root.querySelectorAll<HTMLDialogElement>(
    'dialog[closedby="any"]',
  )) {
    dialog.addEventListener("click", (event) => {
      if (event.target !== dialog) return;
      const rect = dialog.getBoundingClientRect();
      const isDialogContent =
        rect.top <= event.clientY &&
        event.clientY <= rect.top + rect.height &&
        rect.left <= event.clientX &&
        event.clientX <= rect.left + rect.width;
      if (!isDialogContent) {
        dialog.close();
      }
    });
  }
}
