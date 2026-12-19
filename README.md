# 🪑 Qwen Craft Crew

I trained a small swarm of agents to work together in an artisanal workshop. Each agent can only see the materials on its own bench, so the crew has to figure out what to share and who should build what.

All three agents share the same model, Qwen3 4B Instruct 2507. After training with GRPO, the crew went from completing **36% of test orders to 78%** and developed some interesting communication and collaboration patterns.

[![Three agents work together to build a chair and a shelf. Play the full replay.](assets/video.webp)](assets/video.mp4)

📝 [Read the full story in my blog post](https://huggingface.co/blog/anakin87/qwen-craft-crew)

🤗 [Trained model](https://huggingface.co/anakin87/Qwen-Craft-Crew-4B) · [Dataset](https://huggingface.co/datasets/anakin87/craft-crew-orders) · [Test traces](https://huggingface.co/datasets/anakin87/qwen-craft-crew-test-traces) · [Training dashboard](https://huggingface.co/spaces/anakin87/Qwen-Craft-Crew-4B-Trackio)

**In this README**

- [The experiment](#the-experiment)
- [A tour of the code](#a-tour-of-the-code)
  - [Inside a game](#inside-a-game)
- [Using this repo](#using-this-repo)
  - [Setup](#setup)
  - [Evaluation](#evaluation)
    - [Evaluate a base model](#evaluate-a-base-model)
    - [Evaluate the trained model](#evaluate-the-trained-model)
  - [Training](#training)
- [Acknowledgements](#acknowledgements)

## The experiment

Inspired by the [s³ paper](https://arxiv.org/abs/2611.08615) and the [Hugging Face reproduction](https://huggingface.co/blog/training-swarms), I wanted to try training an agent swarm with GRPO on a fun problem of my own.

Three agents work in a small workshop. They have wood, metal and bricks and can craft chairs, walls, shelves and houses.

The crew receives an order for two items. Each agent knows the recipes and its own supplies, but doesn't know what materials the others have.

The agents can use three tools.

- 💬 `message` — send a message to a teammate or to everyone.
- ➡️ `transfer` — give one unit of material to a teammate.
- 🔨 `craft` — make an item using your own materials.

The crew has a budget of 30 tool calls per game. I generated 2,186 training problems and 100 test problems ([dataset](https://huggingface.co/datasets/anakin87/craft-crew-orders), [generation script](generate_data.py)). Each order requires at least 1, 2 or 3 transfers to complete. Both splits are roughly balanced across these three difficulty levels.

After GRPO training, order completion jumped from 36% to 78%.

Looking through the games, I noticed a few interesting ways the agents had learned to help each other. For example, in almost every game, all three started by telling each other what materials they had. They also started suggesting what their teammates could build. The biggest gains came on orders where the agents depended most on each other.

I also tried training another model. That crew learned to complete orders without saying a word. :-)

If I've made you curious, [read the full story in my blog post](https://huggingface.co/blog/anakin87/qwen-craft-crew).

## A tour of the code

If you want to explore the code, start with [`workshop/rollout.py`](workshop/rollout.py).

Both training and evaluation use the same code to play a game.

```text
              train.py          evaluate.py
                  │                  │
                  └────────┬─────────┘
                           ▼
                      rollout.py
                       run_team()
                           │
                  3 × run_agent()
                           │
             ┌─────────────┼─────────────┐
             ▼             ▼             ▼
        prompts.py      chat.py     environment.py
```

- [`environment.py`](workshop/environment.py) defines the rules of the workshop, the tools and how agents interact.
- [`prompts.py`](workshop/prompts.py) prepares the messages each agent sees.
- [`chat.py`](workshop/chat.py) takes care of chat templates, tokenization and tool call parsing.
- [`rollout.py`](workshop/rollout.py) brings everything together and computes the reward.

### Inside a game

`run_team()` creates a shared `Workshop` and starts three asynchronous `run_agent()` tasks, one per agent.

Each agent has its own conversation history and follows this loop.

```text
prompts.opening()          → Prepare the system and user messages
        ↓
chat.prompt()              → Convert the messages into tokens
        ↓
sampler.generate()         → Ask the model what to do next
        ↓
chat.tool_calls()          → Extract tool calls from the response
        ↓
workshop.run()             → Execute each tool call
        ↓
workshop.receive_updates() → Collect updates from teammates
        ↓
prompts.turn_messages()    → Prepare tool results and updates
        ↓
chat.then()                → Append them to the conversation
        ↓
    Repeat from sampler.generate()
```

Each agent can take its next action without waiting for the others to finish their turn.

If an agent doesn't call a tool and has no pending updates, it waits until a teammate sends a message, transfers a material or delivers an item.

At the end of the game, `run_team()` collects the three trajectories and computes a shared reward for the crew.

## Using this repo

### Setup

You'll need [uv](https://docs.astral.sh/uv/). Clone the repository and run the following commands from its root.

```sh
git clone https://github.com/anakin87/qwen-craft-crew.git
cd qwen-craft-crew
```

The commands below use the `gpu` dependency group to serve models and train on Linux (x86_64) with CUDA. If you just want to evaluate against an existing vLLM server (for example, locally on a Mac with vLLM Metal), the base dependencies are enough.

### Evaluation

#### Evaluate a base model

In my experiment, I used `Qwen/Qwen3-4B-Instruct-2507` and `LiquidAI/LFM2.5-1.2B-Instruct`. Here's how to evaluate Qwen.

Start a vLLM server with Qwen:

```sh
uv run --group gpu vllm serve Qwen/Qwen3-4B-Instruct-2507 \
    --host 127.0.0.1 --max-model-len 16384
```

In a second terminal, evaluate the model on the 100 test problems with four attempts per problem:

```sh
uv run python evaluate.py --model Qwen/Qwen3-4B-Instruct-2507 \
    --rollouts 4 --concurrency 48 --out runs/qwen-base.jsonl
```

To evaluate Liquid, use `LiquidAI/LFM2.5-1.2B-Instruct` in both commands.

`evaluate.py` supports Qwen3 and LFM2 instruct models. To add another model family, point your coding agent at [`workshop/chat.py`](workshop/chat.py), which handles chat templates and tool calls.

#### Evaluate the trained model

The checkpoint used in the article is **step 440**, a LoRA adapter for Qwen3 4B Instruct 2507. Download the adapter and serve it alongside the original Qwen model:

```sh
uv run hf download anakin87/Qwen-Craft-Crew-4B adapter_config.json adapter_model.safetensors \
    --revision 874da2752e26c1284fafca5474ba743f0a564bd5 --local-dir runs/step-440

uv run --group gpu vllm serve Qwen/Qwen3-4B-Instruct-2507 \
    --host 127.0.0.1 --max-model-len 16384 \
    --enable-lora --max-lora-rank 32 --lora-modules step-440=runs/step-440
```

In the second terminal, run evaluation:

```sh
uv run python evaluate.py --model step-440 \
    --tokenizer Qwen/Qwen3-4B-Instruct-2507 --rollouts 4 --concurrency 48 \
    --out runs/step-440.jsonl
```

### Training

Training uses two GPUs. Start vLLM on GPU 0:

```sh
CUDA_VISIBLE_DEVICES=0 VLLM_SERVER_DEV_MODE=1 VLLM_ALLOW_RUNTIME_LORA_UPDATING=1 \
    uv run --group gpu vllm serve Qwen/Qwen3-4B-Instruct-2507 \
    --host 127.0.0.1 --enable-lora --max-lora-rank 32 --max-loras 6 \
    --max-model-len 40960 --gpu-memory-utilization 0.90
```

In a second terminal, train the LoRA adapter on GPU 1:

```sh
CUDA_VISIBLE_DEVICES=1 uv run --group gpu accelerate launch --num_processes 1 train.py \
    --lr 3e-5 --lora-config '{"r":32,"lora_alpha":64,"target_modules":"all-linear"}' \
    --concurrent-teams 48 --updates 450
```

For more details on training, [read the blog post](https://huggingface.co/blog/anakin87/qwen-craft-crew).

## Acknowledgements

This experiment was inspired by the [s³ paper](https://arxiv.org/abs/2611.08615) and [Hugging Face's reproduction](https://huggingface.co/blog/training-swarms). I adapted their [TRL example](https://github.com/huggingface/trl/tree/5079171f2deaf1bd7ff173c1ba66a152e909fa73/examples/async_grpo_s3_aggregation) for my workshop.
