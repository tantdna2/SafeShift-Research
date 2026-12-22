# SafeShift Studio · CT3-M2 V3

The interface retains the Vietnamese labels and Design System v2.0 of the accepted application. Each preset is synthetic. Choose a mode based on what you want to inspect.

| Mode | How to start | What persists |
|---|---|---|
| Offline snapshot | Open either local HTML file | The original snapshot stays unchanged. |
| Read-only server | Run the command below | Review writes are disabled. |
| Writable synthetic session | Omit `--readonly` | Session artifacts stay under the checkout. |

1. Open [v11](../demo/studio.html) locally. Start in **Tổng quan** to inspect capacity.
2. Switch to **Hàng đợi** to inspect rank and case details. Check **Nhật ký** and **Kiểm chứng** to distinguish review events from source evidence.
3. Compare the [overload preset](../demo/overload.html). Observe which work remains outside capacity. The offline HTML is a self-contained snapshot with client-side interactions.

![Synthetic queue in the offline Studio](../assets/studio/queue.png)

## Loopback server

```shell
python -B -m scripts.run_ct3_ui serve --preset v11 --readonly --host 127.0.0.1 --port 0
```

Copy the complete printed URL, including its dynamically allocated port. If a file opens as source, open the extracted HTML with Chrome. If the loopback URL stops responding, check that the terminal is still running and use the URL of the current session. Ctrl+C ends the server. For a writable synthetic session, omit `--readonly`. Keep session files private. Audit writes are confined to fresh paths beneath `data/processed/` in the current checkout. Links, junctions and existing output files are rejected. Use a trusted local directory without competing writers. No remote deployment, real reviewer or custody workflow is supported for this demonstration.

The [V3 bundle pins](../results/ct3/manifest.json) identify both HTML files. The release tests regenerate both from the Python exporter. Technical checks exercise the interface. They measure neither reviewer accuracy nor time saved.
