import { MotionConfig } from "motion/react";
import { Toaster } from "@/components/ui/sonner";
import { TooltipProvider } from "@/components/ui/tooltip";
import { useTheme } from "@/hooks/useTheme";
import { ConsolePage } from "@/pages/Console";

export function App() {
  const { theme, resolvedTheme, setTheme } = useTheme();

  return (
    <MotionConfig reducedMotion="user">
      <TooltipProvider delay={200}>
        <ConsolePage theme={theme} onThemeChange={setTheme} />
        <Toaster
          theme={resolvedTheme}
          position="bottom-right"
          richColors
          closeButton
        />
      </TooltipProvider>
    </MotionConfig>
  );
}

export default App;
