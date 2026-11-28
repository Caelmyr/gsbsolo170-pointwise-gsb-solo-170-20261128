# SilverStrip

SilverStrip is a local inspection workspace for scans of a photographic negative, a contact proof or a transmission wedge. It stores the original detector image and optional native support mask. Findings can be reproduced, reviewed and included in an evidence packet.

Run `docker compose up --build -d` and open `http://127.0.0.1:8235/`. For an offline build, put the pinned wheels in `.wheelhouse/` and build from a local Python 3.11 image. Compose stores evidence in the named data volume.

- Open the synthetic N-6 strip or upload a scan. Set the capture to **film-negative** or **contact-positive** so the Contact proof view uses the recorded polarity. **Download detector photo** always returns the recorded codes. **Download contact proof** returns a viewing PNG.
- Save two fixed native marks in **Negative reference ledger**, choosing the submission purpose: detector codes or contact proof. In **Contact proof repeat**, choose that exact saved geometry on an aligned capture to read the same positions and the surrounding support windows. The repeat confirms the two witness codes against the saved originals — identical codes for a detector-codes purpose, or one shared same/complement relation matching the recorded polarity for a contact-proof purpose — and only a verified repeat offers the matching current-photo download.
- Save a known film transmission crop and reference light in **Film transmission density ledger**. **Film transmission density repeat** can reopen its native crop. Density is relative to the supplied clear-film light and skips zero or unmeasured light.
- Inspect and reproduce a saved finding, then use **Exchange** to export the report and measured evidence.

N-6 and the example wedge are procedural. The contact view is a simple digital complement for scans marked as negatives. It is not chemical colour correction or a reconstruction of unmeasured film.
