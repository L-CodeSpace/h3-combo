"""Apply the H3 variation extension to a fresh, pinned Tela source tree."""

import shutil
import subprocess
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
revision = "2fad9cdcaf5e39f2874c142f259dcad89a1a098e"
if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip() != revision:
    raise RuntimeError("Expected Tela v0.6.3")
src = root / "native/src"
shutil.copyfile(Path(__file__).with_name("slerp.h"), src / "slerp.h")


def insert(path: Path, anchor: str, replacement: str) -> None:
    text = path.read_text(encoding="utf-8")
    if text.count(anchor) != 1:
        raise RuntimeError(f"Unexpected Tela source in {path}")
    path.write_text('#include "slerp.h"\n' + text.replace(anchor, replacement), encoding="utf-8")


pack = src / "models/h3/pack.cpp"
signature = "std::vector<float> normal(std::size_t count, std::uint64_t seed, std::uint32_t stream)"
insert(
    pack,
    signature + " {",
    signature.replace(" normal(", " base_normal(") + " {",
)
wrapper = """
std::vector<float> normal(std::size_t count, std::uint64_t seed, std::uint32_t stream) {
  const auto [other, percent] = h3_combo::variation;
  if (percent == 0 || seed == other) return base_normal(count, seed, stream);
  if (percent == 100) return base_normal(count, other, stream);
  auto noise = base_normal(count, seed, stream);
  h3_combo::slerp(noise, base_normal(count, other, stream), percent / 100.);
  return noise;
}
"""
source = pack.read_text(encoding="utf-8")
end = source.index("\nstruct Frame {", source.index(" base_normal("))
pack.write_text(source[:end] + wrapper + source[end:], encoding="utf-8")

anchor = "void tela_close(tela_engine* engine) { delete engine; }"
insert(
    src / "engine/c_api.cpp",
    anchor,
    """
TELA_API int tela_render_slerp(tela_engine* engine, const tela_inputs* inputs,
                               tela_outputs* outputs,
                               uint64_t seed, unsigned percent) {
  if (!engine) return tela_render(engine, inputs, outputs);
  return guarded_locked(*engine, [&] {
    if (!inputs || !outputs || inputs->request || percent > 100)
      throw std::runtime_error("tela_render_slerp: invalid inputs");
    struct Scope {
      h3_combo::Variation saved = h3_combo::variation;
      ~Scope() { h3_combo::variation = saved; }
    } scope;
    h3_combo::variation = {seed, percent};
    tela::engine::detail::render(*engine, *inputs, *outputs);
  });
}
"""
    + anchor,
)

# Exercise the actual patched Philox/Box-Muller sampler without any CUDA dependency.
patched = pack.read_text(encoding="utf-8")
sampler = patched[patched.index("using Words =") : patched.index("struct Frame {")]
test = Path(__file__).with_name("test.cpp").read_text(encoding="utf-8")
(root / "test_slerp.cpp").write_text(test.replace("// PACKER", sampler), encoding="utf-8")
