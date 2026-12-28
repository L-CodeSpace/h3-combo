import { useCallback, useEffect, useState } from "react";

export type ThemeMode = "system" | "light" | "dark";
export type ResolvedTheme = "light" | "dark";

const THEME_STORAGE_KEY = "h3_combo_theme";

function readStoredTheme(): ThemeMode {
  try {
    const raw = window.localStorage.getItem(THEME_STORAGE_KEY);
    if (raw === "light" || raw === "dark" || raw === "system") {
      return raw;
    }
  } catch {
    // 忽略受限环境异常
  }
  return "system";
}

function getSystemTheme(): ResolvedTheme {
  if (typeof window === "undefined" || !window.matchMedia) {
    return "light";
  }
  return window.matchMedia("(prefers-color-scheme: dark)").matches
    ? "dark"
    : "light";
}

function applyThemeToDocument(resolved: ResolvedTheme) {
  const root = document.documentElement;
  const isDark = resolved === "dark";
  const changed = root.classList.contains("dark") !== isDark;

  // 切换明暗主题时短暂冻结一帧 CSS transition，避免背景瞬切而输入框/按钮延迟过渡导致闪屏
  let styleEl: HTMLStyleElement | null = null;
  if (changed && document.head) {
    styleEl = document.createElement("style");
    styleEl.textContent =
      "*,*::before,*::after{-webkit-transition:none!important;transition:none!important}";
    document.head.appendChild(styleEl);
  }

  root.classList.toggle("dark", isDark);
  root.style.colorScheme = resolved;

  if (styleEl) {
    void window.getComputedStyle(root).opacity;
    const node = styleEl;
    window.setTimeout(() => {
      node.remove();
    }, 1);
  }
}

export function useTheme() {
  const [theme, setThemeState] = useState<ThemeMode>(readStoredTheme);
  const [systemTheme, setSystemTheme] = useState<ResolvedTheme>(getSystemTheme);

  const resolvedTheme: ResolvedTheme =
    theme === "system" ? systemTheme : theme;

  useEffect(() => {
    applyThemeToDocument(resolvedTheme);
  }, [resolvedTheme]);

  useEffect(() => {
    if (!window.matchMedia) return;
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const handleChange = (event: MediaQueryListEvent) => {
      setSystemTheme(event.matches ? "dark" : "light");
    };
    mq.addEventListener("change", handleChange);
    return () => {
      mq.removeEventListener("change", handleChange);
    };
  }, []);

  const setTheme = useCallback((next: ThemeMode) => {
    setThemeState(next);
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, next);
    } catch {
      // 忽略存储写入受限异常
    }
  }, []);

  return {
    theme,
    resolvedTheme,
    setTheme,
  } as const;
}
