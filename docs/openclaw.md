# Using memkeeper with OpenClaw

This sets up memkeeper as a local MCP server for OpenClaw, with embeddings and
reranking on your own machine. You don't need an OpenClaw model provider, a
Gateway service or a messaging channel for it.

## 1. Set up local semantic memory

Install memkeeper if you don't have it yet (see the
[Quickstart](../README.md#quickstart)), then set two paths. A store in your home
folder is shared by all your projects.

```bash
MEMKEEPER_BIN="${MEMKEEPER_BIN:-$HOME/.local/bin/memkeeper}"
MEMKEEPER_STORE="${MEMKEEPER_STORE:-$HOME/.memkeeper/store.sqlite}"
```

Download the local models (about 2.1 GB) and create the store:

```bash
"$MEMKEEPER_BIN" pull-models
"$MEMKEEPER_BIN" init --store "$MEMKEEPER_STORE" --json
"$MEMKEEPER_BIN" doctor --store "$MEMKEEPER_STORE" --json
```

In the last output, the `semantic.models` check should have the status `ok`. The
overall status can say `ok` while that check still shows a warning, so read the
check itself. If it says the models are missing, run `pull-models` again.

## 2. Register the MCP server

```bash
openclaw mcp add memkeeper \
  --command "$MEMKEEPER_BIN" \
  --arg mcp \
  --env "MEMKEEPER_STORE=$MEMKEEPER_STORE" \
  --env "MEMKEEPER_REQUIRE_SEMANTIC=1" \
  --include "stats,search,get,memory_list,entity_search,graph_neighbors,graph_context,dream_graph,remember,pack,candidate_submit,candidate_list" \
  --timeout 30 \
  --connect-timeout 30
```

`MEMKEEPER_REQUIRE_SEMANTIC=1` makes search fail with an error instead of quietly
falling back to keyword matching.

The list leaves out `forget`, `entity_upsert`, `relationship_upsert` and `verify`.
Add them only if you want OpenClaw to delete memories or edit the graph and
metadata directly.

If the OpenClaw Gateway is running, `openclaw mcp add` also needs `--no-probe`.

## 3. Check the connection

```bash
openclaw mcp doctor memkeeper --probe --json
```

`--probe` doesn't work while the Gateway is running, so stop it first.

## Using an API for embeddings or reranking

The local models are the default. An API provider receives the text of your
memories, and it changes the store's vectors. Use a separate store for it, or
re-embed on purpose first: see
[Off-device semantic](../README.md#off-device-semantic-no-model-download) and
[Switching the embedding model](../README.md#switching-the-embedding-model).

## Removing it

```bash
openclaw mcp unset memkeeper
```

Your store and the models stay where they are until you delete them.
