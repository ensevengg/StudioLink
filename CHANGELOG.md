# Changelog

All notable changes to StudioLink are documented here. Versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed

- `sdl help` prints the same overview as `sdl --help` instead of its own text.
  That overview now has a few examples, and `sdl sync --help` shows that the
  three link-mode flags exclude each other.
- Two link-mode flags together (`--copy --hard-link`) are refused with the
  usual usage message. The exit code is still 2.

### Fixed

- A sync that stopped half way, for example on a full disk, no longer makes
  later syncs in another link mode fail with "already exists and is not
  verified". This covers a vision model with only one of its two files
  converted, and a re-pull whose new or old files could not be handled.
  `sdl prune` also removes such half-converted vision models. A file you put
  in place of an import yourself is still left alone.
- Copies on exFAT, FAT and some network drives are recognised after the drive
  is reconnected with new inode numbers. StudioLink compares the whole file
  with Ollama's until the next sync records the new numbers.
- One leftover import folder that StudioLink cannot read or clean up no longer
  stops every sync and prune; it is skipped with a warning. `sdl doctor` now
  lists such folders, including ones with an unreadable marker file, and
  reports a `.studiolink-transactions` that is a link or a file.
- A configuration StudioLink cannot read, such as a path with an unknown
  `~user`, prints an error instead of a traceback.

## [0.3.1] - 2026-12-27

### Changed

- Faster startup. Every command starts about 10 ms sooner. `sdl help` and
  `sdl upgrade` no longer read the configuration. With
  `STUDIOLINK_OLLAMA_MODELS_DIR` or `OLLAMA_MODELS` set, StudioLink no longer
  asks systemd where Ollama keeps its models, so a slow or hung `systemctl`
  (up to 5 s) no longer delays every command.
- Faster cleanup after a re-pull when LM Studio holds many files. The scan for
  your own links before each old import is deleted, and before `sdl prune`,
  reads entry types from the folder listing instead of checking every file.
  It still runs in full right before each deletion.
- A folder in LM Studio that can be listed but not opened now stops that
  deletion on every Python version. On Python 3.14 it went unnoticed.
- Faster first sync with `--hard-link` and `--symbolic-link` (the default
  modes). Each sync still runs `lms import` until one import of a link mode
  leaves exactly the link StudioLink would make, and nothing else, where
  StudioLink expects it; StudioLink then creates the remaining links itself
  instead of launching `lms` for every file (about 0.15 s each, more on a cold
  or slow machine). If LM Studio's home pointer or settings change during the
  sync, `lms import` proves the folder again. A link that fails falls back to
  `lms import`. Copy mode is unchanged. Records of these imports store no
  `lms` command line.
- Faster `sdl sync` with vision models: one `lms ls --json` now checks every
  projector bundle until the sync changes a file in LM Studio's library,
  instead of one per bundle. A sync where nothing changed launches `lms` once,
  however many bundles there are. Bundles LM Studio does not index as
  vision-capable no longer cost 4.5 s and 10 `lms` launches each on every
  sync: unchanged ones share one wait of up to 4.5 s. Every bundle that
  replaces something (re-pulled, repaired, converted or not yet confirmed)
  still gets its own check, taken after its files are in place, before any
  previous files are removed.
- Faster first sync of several vision models: newly imported bundles that
  replace nothing are checked together, from one `lms ls --json` taken after
  the sync's last file change, sharing one wait if LM Studio is slow to index
  them. Until then each is saved as not yet confirmed, as after a failed
  check, so an interrupted sync is finished by the next one without importing
  again. Copy mode still checks each bundle right after its copy. A bundle
  whose files changed before its check is reported as an error.

### Fixed

- `sdl sync --direct` imports now show up in LM Studio. They kept the Ollama
  blob name, and LM Studio only lists files ending in `.gguf`, so sync reported
  "synced" for a model nobody could load. Imports made that way are shown as
  pending by `sdl status`, and the next sync makes them again: with `--direct`
  under the new name, without it as a normal import. If Ollama no longer has
  the weights, pull the model again first.
- On Windows, `sdl sync` and `sdl prune` check that no other program has an old
  import open before changing anything, and say which file to close. Sync used
  to place the new import and then fail, leaving a file StudioLink did not
  track; prune could delete half of a vision model.
- Error messages show Windows paths without doubled backslashes, and explain
  that symbolic links need Developer Mode.
- `sdl prune` no longer deletes imports made from another Ollama store when
  that store can't be read, for example because its drive is unplugged. It
  treated their models as deleted from Ollama; with `--copy` the import could
  be the only copy left.
  This also holds for a store you deleted on purpose: prune keeps and lists
  those imports.
- Hard-linked imports are no longer mistaken for someone else's file after
  another Ollama model reuses the same weights (for example a custom model made
  with `ollama create`). Ollama updates the file's modification time then, which
  made `sdl sync` fail with "Refusing to remove a changed or unverified import"
  after a re-pull and made `sdl prune` leave the old model behind.
- On Linux with Python 3.12 or 3.13, rebuilding an existing import as a copy
  (for example `sdl sync --all --copy` after a hard-link sync) clones the file
  on btrfs and XFS instead of writing every byte again, saving the time and
  disk space of a second copy. Other filesystems and platforms copy as before.
- A hung `lms` no longer blocks a sync for hours. Hard-link and symbolic-link
  imports, which move no data, now time out after 60 s instead of an hour.
  Once `lms import` (in a link mode) or `lms ls` has timed out, later calls of
  that same command in the same run fail at once with an error saying so,
  instead of each model waiting out its own timeout: ten models used to wait
  up to 10 hours, now 60 s. `--copy` imports keep their one-hour limit and are
  always tried. The next `sdl` command asks `lms` again.

## [0.3.0] - 2026-11-18

### ⚠️ Behavior changes — read before upgrading

- **`sdl prune` now deletes LM Studio files.** In 0.2.0 it only removed
  staging aliases and sync records. It now also removes the LM Studio model
  files that StudioLink imported, when Ollama no longer has the model or has
  replaced it. Files StudioLink has no verifiable record of are left alone, and
  prune refuses to run after an incomplete Ollama scan or when either model
  library is unavailable. Run `sdl prune --dry-run` first to preview.
- **State file upgraded to schema v2.** `~/.studiolink/state.json` is migrated
  automatically, and 0.2.0 records remain readable. Downgrading to 0.2.0 will
  not crash, but the next 0.2.0 save drops vision/projector metadata.

### Added

- Support for Ollama 0.40+ model storage (`manifests-v2/`), alongside the
  legacy `manifests/` tree. Ollama manifest lists use their GGUF child;
  MLX-only models are reported as unsupported.
- Sync of vision models that ship with a projector (`mmproj`) file; both files
  land together in LM Studio.
- `sdl sync <model> --direct` to import a single-file model without a
  human-readable alias.
- Automatic link mode: without `--hard-link`, `--symbolic-link` or `--copy`,
  sync uses hard links when they work, otherwise symbolic links, otherwise
  copies, and says which it picked. Already-synced models keep their mode.
- Linux: finds Ollama's model store for the official installer, distro
  packages (`/var/lib/ollama` on Arch/CachyOS), a relocation set in the
  `ollama` systemd unit, and `~/.ollama/models`.
- `sdl doctor` reports the link mode sync will use, probing real links even
  before StudioLink's directories exist, and checks LM Studio model inventory
  (`lms ls --json`).

### Fixed

- Interrupted LM Studio imports are recovered on the next sync or prune.
- Sync verifies imported files and repairs missing ones instead of skipping.
- Sync and prune no longer run concurrently across processes.
- Identical model files shared by several Ollama tags are reused.
- Ollama blobs are validated and incomplete scans are reported.
- Symlinked imports and the hard-link fallback work on Windows.
- Symbolic-link and copy modes work when hard links are blocked by
  `fs.protected_hardlinks` or a read-only Ollama store (Linux system service).
- `--hard-link` failures explain why and suggest another mode.
- Prune removes the empty LM Studio folders an import leaves behind.
- Imports stay recognised when Linux renumbers devices across reboots (btrfs
  subvolumes, NVMe enumeration order).
- On Linux, a store that holds models wins over an empty one the Ollama
  service created, and `sdl prune` keeps imports whose weights still exist in
  another Ollama store instead of deleting them.
- Copy imports are no longer read back in full after copying; 0.2.0 copy
  records are compared once and then remembered.
- Leftover files from an interrupted import no longer abort sync or prune;
  `sdl doctor` lists them.
- An unreadable `state.json` is kept as `state.json.corrupt-<time>` before
  sync or prune saves new records; read-only commands leave it alone, and if
  it cannot be moved aside, sync and prune stop before changing anything.
- Replacing a re-pulled model, like `sdl prune`, keeps an LM Studio file that a
  symbolic link or Windows junction you made still points to, including links
  to its folder and links spelled through the real path of a relocated models
  directory. If the models directory cannot be fully scanned, the old file is
  kept and prune refuses to run. Prune says which files it kept and why.
- `status` degrades gracefully when a library is unavailable; state writes are
  durable and tolerate a UTF-8 BOM.

## [0.2.0]

Initial release under the `ensevengg` organization.
