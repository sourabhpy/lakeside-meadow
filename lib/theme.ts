"use client";

const listeners = new Set<() => void>();

function notify() {
  listeners.forEach((fn) => fn());
}

export function getIsDarkTheme(): boolean {
  if (typeof document === "undefined") return true;
  return document.documentElement.classList.contains("dark");
}

export function setDarkTheme(nextDark: boolean): void {
  if (typeof document === "undefined") return;
  document.documentElement.classList.toggle("dark", nextDark);
  notify();
}

export function toggleTheme(): void {
  setDarkTheme(!getIsDarkTheme());
}

export function subscribeToTheme(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}
