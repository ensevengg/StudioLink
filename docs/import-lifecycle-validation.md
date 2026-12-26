# Validation limits

What the automated tests do not cover, as of the release after 0.3.1. Before 0.3.1 the whole import life cycle was also run by hand with real Ollama and LM Studio on Linux and on Windows 11 (NTFS).

- Native macOS was never tested.
- Fixtures are tiny GGUF headers: they check importing and the file lifecycle, not model loading or multi-gigabyte throughput.
- Disk exhaustion, timeouts and permission failures are injected; no test fills a physical disk, cuts power, or kills the real CLI during a large copy.
- exFAT, network shares and durability after power loss were not tested on real drives; inode changes after a remount are simulated. Inode and link-count checks show sharing, not measured disk space.
- The opt-in real-`lms` tests (`STUDIOLINK_TEST_REAL_LMS=1`, last run against `lms` commit `71bd99c`) run without an LM Studio daemon, so `lms ls` projector pairing is covered only by the fake inventory.
- Known gaps: the state file's parent directory is not fsynced after the replace, and model names from manifest paths are printed without stripping control characters.
