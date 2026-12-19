import json
import sys

with open("source.ipynb", encoding="utf-8") as f:
    nb = json.load(f)

for i, c in enumerate(nb["cells"]):
    src = "".join(c["source"]).strip()
    outputs = c.get("outputs", [])
    out_types = [o.get("output_type", "") for o in outputs]
    print(f"==================== CELL {i} [{c['cell_type'].upper()}] ====================")
    print(src)
    print("--- OUTPUTS ---")
    for out in outputs:
        if out.get("output_type") == "stream":
            print("[stream]", "".join(out.get("text", []))[:300])
        elif out.get("output_type") in ("display_data", "execute_result"):
            data = out.get("data", {})
            if "text/plain" in data:
                print(f"[{out.get('output_type')}]", "".join(data["text/plain"])[:300])
            if "image/png" in data:
                print("[image/png: plot present]")
        elif out.get("output_type") == "error":
            print("[ERROR]", out.get("ename"), out.get("evalue"))
    print("\n")
