BINARY = bx
VERSION = $(shell grep '^version' Cargo.toml | head -1 | sed 's/.*"\(.*\)"/\1/')

.PHONY: test
test:
	./tests/run.sh

.PHONY: test-unit
test-unit:
	cargo test

# npm launcher: hermetic, no API key or network needed.
.PHONY: test-npm
test-npm:
	node --test 'npm/brave-search-cli/test/*.test.js'

.PHONY: build
build:
	cargo build --release

# ── Cross-compilation (all via Docker) ────────────────────────────────

.PHONY: linux-amd64
linux-amd64:
	docker build -t $(BINARY)-$@ --build-arg TARGET=x86_64-unknown-linux-musl .
	$(call docker-extract,$(BINARY)-$@,$@)

.PHONY: linux-arm64
linux-arm64:
	docker build -t $(BINARY)-$@ --build-arg TARGET=aarch64-unknown-linux-musl .
	$(call docker-extract,$(BINARY)-$@,$@)

.PHONY: darwin-amd64
darwin-amd64:
	docker build -f Dockerfile.darwin -t $(BINARY)-$@ \
	  --build-arg TARGET=x86_64-apple-darwin .
	$(call docker-extract,$(BINARY)-$@,$@)

.PHONY: darwin-arm64
darwin-arm64:
	docker build -f Dockerfile.darwin -t $(BINARY)-$@ \
	  --build-arg TARGET=aarch64-apple-darwin .
	$(call docker-extract,$(BINARY)-$@,$@)

.PHONY: windows-amd64
windows-amd64:
	docker build -f Dockerfile.windows -t $(BINARY)-$@ \
	  --build-arg TARGET=x86_64-pc-windows-gnu .
	$(call docker-extract,$(BINARY)-$@,$@,.exe)

.PHONY: windows-arm64
windows-arm64:
	docker build -f Dockerfile.windows-arm64 -t $(BINARY)-$@ \
	  --build-arg TARGET=aarch64-pc-windows-gnullvm .
	$(call docker-extract,$(BINARY)-$@,$@,.exe)

.PHONY: dist-all
dist-all: linux-amd64 linux-arm64 darwin-amd64 darwin-arm64 windows-amd64 windows-arm64

# Runs from a clean main equal to origin/main. `set -e` stops at the first failed step. A failed
# check or commit restores Cargo.toml and Cargo.lock, and a failed tag or push undoes the local
# commit and tag. The atomic push lands both refs or neither.
.PHONY: release
release:
ifndef NEW_VERSION
	$(error Usage: make release NEW_VERSION=v0.5.0)
endif
	@set -e; \
	fail() { echo "$$*" >&2; exit 1; }; \
	printf '%s\n' "$(NEW_VERSION)" | grep -Eqx 'v[0-9]+\.[0-9]+\.[0-9]+' || fail "NEW_VERSION must be vX.Y.Z (got $(NEW_VERSION))"; \
	branch=$$(git rev-parse --abbrev-ref HEAD); \
	[ "$$branch" = "main" ] || fail "release runs from main, not $$branch"; \
	[ -z "$$(git status --porcelain)" ] || fail "working tree is not clean"; \
	git fetch -q origin main; \
	[ "$$(git rev-parse HEAD)" = "$$(git rev-parse origin/main)" ] || fail "main is not origin/main; pull first"; \
	! git rev-parse -q --verify "refs/tags/$(NEW_VERSION)" >/dev/null || fail "tag $(NEW_VERSION) exists"; \
	version=$$(echo "$(NEW_VERSION)" | sed 's/^v//'); \
	sed -i.bak 's/^version = ".*"/version = "'$$version'"/' Cargo.toml; \
	rm Cargo.toml.bak; \
	{ cargo check --quiet && git add Cargo.toml Cargo.lock && git commit -m "release $(NEW_VERSION)"; } || \
	  { git checkout -q HEAD -- Cargo.toml Cargo.lock; fail "check or commit failed; Cargo.toml and Cargo.lock restored"; }; \
	{ git tag "$(NEW_VERSION)" && git push --atomic origin main "$(NEW_VERSION)"; } || \
	  { git tag -d "$(NEW_VERSION)" >/dev/null 2>&1 || true; git reset -q --keep HEAD~1; fail "tag or push failed; local release commit and tag undone"; }

.PHONY: clean
clean:
	cargo clean
	rm -rf dist

# One container per target, so `make -j dist-all` jobs cannot clobber each other. The `.sha256`
# is what publish-npm.yml and the install scripts verify; macOS before 15 has only `shasum`.
define docker-extract
	mkdir -p dist
	docker rm -f tmp-$(BINARY)-$(2) 2>/dev/null || true
	docker create --name tmp-$(BINARY)-$(2) $(1) /dev/null
	docker cp tmp-$(BINARY)-$(2):/$(BINARY)$(3) dist/$(BINARY)-$(VERSION)-$(2)$(3)
	docker rm tmp-$(BINARY)-$(2)
	cd dist && f=$(BINARY)-$(VERSION)-$(2)$(3) && if command -v sha256sum >/dev/null; then sha256sum "$$f"; else shasum -a 256 "$$f"; fi > "$$f.sha256" || { rm -f "$$f.sha256"; exit 1; }
endef
