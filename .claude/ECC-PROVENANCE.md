# ECC provenance

Source project: https://github.com/affaan-m/ECC
Source revision: 4adeee6732a12d1540f49a4d50a38ce8c97f9a53
Copied from: the previously approved local copies in `agrihungry-front/.claude`
(sibling repository in the AgriHungry workspace), byte-for-byte, without modification.
Upstream license: MIT (as declared in the skill frontmatter).

| File | SHA-256 |
| --- | --- |
| skills/verification-loop/SKILL.md | 9ee288d426660b0c785f534a003a4960fb4d8083a21302d8a4fd9b035b2edbb1 |
| agents/code-reviewer.md | 9dd23be23d65f18126e10f7680fc1eb2576ec54a427d076ff2f870bd0bafd5d2 |
| agents/build-error-resolver.md | acc9e14df59dd28d00f966b3a6cf0d9aeeda7e8a9ab7f1bc442466c0219c35ec |

No hooks, global agents, or plugins are installed. Python adaptations of the
verification phases live in `docs/development-workflow.md`, not in these files.
Codex is the final verifier; each Claude implementation/correction uses a fresh session.
