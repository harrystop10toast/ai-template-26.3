# pvp-rl-env
https://cemc.uwaterloo.ca/sites/default/files/documents/2024/2024EuclidSolution.html
./venv/bin/python3 examples/train_ppo.py --play --strafe --stochastic-play --no-tensorboard --model pvprl_sword_only_strafe_ppo.zip
A Fabric mod for **Minecraft 26.3** (Java 25) that turns the game into a
reinforcement-learning environment for PvP sword combat. External agents connect
over a WebSocket and exchange structured JSON observations + rewards for discrete
actions. See [DESIGN.md](DESIGN.md) for architecture and the full protocol.

## Versions

Minecraft `26.3` · Fabric Loader `0.19.5` · Fabric API `0.163.0+26.3` ·
Loom `net.fabricmc.fabric-loom 1.18-SNAPSHOT` (non-remapping) · Java `25` ·
official Mojang mappings. Java-WebSocket `1.6.0` is bundled into the jar via `include`.

## Build

```bash
./gradlew build
```

The output mod jar is `build/libs/pvp-rl-env-1.0.0.jar`.

## Run in-game

```bash
./gradlew runClient
```

Then in a world (singleplayer or a server where you have command perms):

```
/pvprl start              # open ws://127.0.0.1:8765 and begin ticking
/pvprl start noarena      # keep the current player/world/mobs intact across Gym episode resets
/pvprl summon             # spawn sparring target in front of you
/pvprl opponent           # compatibility alias: train through your own survival player
/pvprl mob <mobType>      # set sparring mob (e.g. /pvprl mob minecraft:vindicator)
/pvprl target auto        # or: /pvprl target <playerName>
/pvprl debug              # toggle a per-step observation/action/reward-ledger readout in chat
/pvprl reset              # teleport to arena, heal, clear effects, give kit
/pvprl reload             # hot-reload config/pvp-rl-env.json
/pvprl status             # print current state
/pvprl stop
```

`/pvprl summon` spawns the configured sparring entity a few blocks ahead of you;
`/pvprl target auto` then locks onto the nearest living entity.

### Train through your survival player

The policy always controls your actual local survival player with normal game inputs. No
stand-in entity is needed for PPO training. `/pvprl opponent` remains only as a compatibility
alias that selects this same local-player mode and does not change any entity or world state.

```
/pvprl opponent
/pvprl start noarena
./venv/bin/python3 examples/train_ppo.py --steps 200000 \
  --model pvprl_aim_ppo.zip --tb-name pvp_combat
```

> **Note:** `ws://127.0.0.1:8765` is a raw WebSocket endpoint, not a web page.
> Opening it in a browser will fail ("site can't be reached"). Connect with the
> Python client (below) or any WebSocket client instead. The mod only drives the
> player while an agent is connected and sending actions — with nothing connected
> it leaves your keyboard alone and does nothing on its own.

## Connect an agent

### 1. Python Environment Setup

Using Python 3.13 (recommended, as PyTorch and Stable-Baselines3 provide pre-built wheels):

```bash
# If venv is not already set up:
python3.13 -m venv venv

# Activate the virtual environment
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Example Scripted Client

```bash
python examples/example_client.py ws://127.0.0.1:8765
```

### 3. Train or Play with PPO Agent

```bash
# Train normalized PPO v2 (saves pvprl_ppo_v2.zip plus matching normalization state)
python examples/train_ppo.py

# Or run inference using the trained policy in-game
python examples/train_ppo.py --play
```

The original `pvprl_ppo.zip` uses unnormalized observations and is intentionally
left untouched. The new default model name starts a separate v2 run; later
invocations resume it automatically. Use `--fresh` only when you deliberately
want to replace the current v2 policy, and keep the `.vecnormalize.pkl` file
beside every v2 model.

### Self-taught aim policy

A second PPO policy turns the view every tick, so the combat policy no longer spends
actions on looking. No aiming rule is coded: it starts from random weights and is rewarded
when its view ray is on the target's hitbox. It first practises in a small simulation,
`train_aim.py` can continue it in the game, but a 30k-step run lowered in-game
accuracy from 97% to 86%, so the simulation-trained model is the one used below.

```bash
./venv/bin/python3 examples/aim_net.py                      # ~5 min, no game needed
./venv/bin/python3 examples/train_aim.py                    # optional, in game (see note)
./venv/bin/python3 examples/train_ppo.py --strafe --aim-net pvprl_turn_ppo.zip \
  --init-from pvprl_sword_only_strafe_ppo.zip --model pvprl_sword_aim_ppo.zip --steps 60000
```

Play it, or measure aim and fight results:

```bash
./venv/bin/python3 examples/train_ppo.py --strafe --play --stochastic-play --no-tensorboard \
  --aim-net pvprl_turn_ppo.zip --model pvprl_sword_aim_ppo.zip
./venv/bin/python3 examples/eval_pvp.py --aim-net pvprl_turn_ppo.zip \
  --model pvprl_sword_aim_ppo.zip
```

`--aim-net` disables the combat policy's look actions. The turn travels as optional
`yaw` / `pitch` degrees on the `action` message, capped at 30 per tick by the mod.

For unattended runs, `PVPRL_AUTOSTART=1` starts the server as soon as a world is joined:

```bash
PVPRL_AUTOSTART=1 ./gradlew runClient --args='--quickPlaySingleplayer "New World"'
```

### Sword duels by self-play

The duel policy chooses forward/back, strafe, jump, sprint and attack every tick. It learns
by fighting earlier copies of itself in a simulator of the 26.3 combat rules, rewarded only
for damage and winning. The aim policy turns the view.

```bash
./venv/bin/python3 examples/train_duel.py --steps 250000000   # ~70 min, no game needed
./venv/bin/python3 examples/train_duel.py --evaluate
./venv/bin/python3 examples/duel_play.py --test 10            # in game, vs the arena mob
```

To fight it yourself:

1. In the game that runs the bot: open the world, `/pvprl start`, then Esc → Open to LAN.
2. Start a second Minecraft 26.3 and join that LAN world.
3. Run `./venv/bin/python3 examples/duel_play.py --opponent <your name> --setup`.

`--setup` puts both players in survival with diamond armor and a diamond sword, unenchanted
(replacing what you wear and hold), heals them and turns off natural regeneration, which the
simulator does not model. Run it again for a rematch.

### Aiming curriculum (recommended before combat)

The checked-in development config can use a durable, stationary target. Reload it
in-game, reset the arena, then train an aim-only policy:

```bash
/pvprl reload
/pvprl reset
./venv/bin/python3 examples/train_ppo.py --aim-only --fresh --steps 200000 \
  --model pvprl_aim_ppo.zip --tb-name pvp_aim
```

This starts each episode at a random yaw/pitch offset, disables damaging actions,
and rewards corrective turns and a centred crosshair. It retains the normal
37-action policy shape. After it consistently holds the target in the centre,
switch `targetEntity` back to `minecraft:husk` and `targetResistance` to `false`,
run `/pvprl reload` and `/pvprl reset`, then fine-tune the same model without
`--aim-only`:

```bash
./venv/bin/python3 examples/train_ppo.py --steps 200000 \
  --model pvprl_aim_ppo.zip --tb-name pvp_combat
```

### Strafe-combat curriculum

Fine-tune a compatible movement/aim/combat checkpoint into a **separate** strafe
model. The source checkpoint is not changed; its policy weights and observation
normalization are transferred, and the added diagonal strafe-attack actions are
trained alongside the existing combat rewards. Every swing is gated until the
previous observation reports at least 84.8% attack charge; jump-attacks are also
withheld until the player is descending. When a swing is withheld, forward/strafe
movement continues, so the bot can keep chasing and dodging while the sword recharges.
PPO samples left/right strafes during training, and `--stochastic-play` keeps that
variation at inference. Skeleton targets get Slowness and
Resistance V after each summon: they stay stationary, keep aiming and firing, and
do not die from ordinary combat damage. A narrowly passing arrow from a ranged
target earns a small, one-time reward when it passes within 1.5 blocks without
damaging the player.

In the Minecraft chat, set the sparring target to a skeleton and start the
environment:

```bash
/pvprl mob minecraft:skeleton
/pvprl start
```

Then, in a terminal, initialize the new model from your existing movement checkpoint
(which should have been initialized from a compatible aim/combat checkpoint).
Its matching `.vecnormalize.pkl` file must also be present. The strafe run writes
to a new model path so your source stays intact:

```bash
./venv/bin/python3 examples/train_ppo.py --strafe \
  --init-from pvprl_movement_ppo.zip --steps 300000 \
  --model pvprl_strafe_skeleton_ppo_v2.zip --tb-name pvp_strafe_skeleton
```

`--steps` is the number of additional environment steps for that invocation; each
resume with `--steps 300000` adds another 300,000 steps.

Older shield-enabled checkpoints can be transferred into the sword-only action
and observation spaces. Use the old checkpoint with `--init-from` and save to a
new model filename; do not resume it in place.

To pause for Minecraft shutdown, press **Ctrl+C in the training terminal**; the
trainer saves `pvprl_strafe_skeleton_ppo_v2.zip` and its matching
`pvprl_strafe_skeleton_ppo_v2.vecnormalize.pkl`. Later, reopen the world, keep the skeleton
mob setting, run `/pvprl start`, and resume with the same model path **without**
`--init-from`:

```bash
./venv/bin/python3 examples/train_ppo.py --strafe --steps 300000 \
  --model pvprl_strafe_skeleton_ppo_v2.zip --tb-name pvp_strafe_skeleton
```

Training also writes periodic recovery checkpoints under `checkpoints/`. To play
the learned policy, use:

```bash
./venv/bin/python3 examples/train_ppo.py --strafe --play \
  --model pvprl_strafe_skeleton_ppo_v2.zip --stochastic-play
```

### Live TensorBoard dashboard

`requirements.txt` includes TensorBoard. Install the project dependencies, then run the
dashboard in a second terminal while training:

```bash
./venv/bin/python3 -m pip install -r requirements.txt
./venv/bin/python3 -m tensorboard.main --logdir pvprl_tb --port 6006
```

Open <http://localhost:6006/>. The **Scalars** page shows `rollout/ep_rew_mean`,
`rollout/ep_len_mean`, policy entropy, KL divergence, losses, and explained variance as
they are written. Training logs to `pvprl_tb` by default; choose another directory or a
distinct run label with `--tb-log <dir>` and `--tb-name <name>`.

## Configuration

`config/pvp-rl-env.json` is created on first launch and is hot-reloadable via
`/pvprl reload`. It controls host/port, observation cadence (`obsEveryNTicks`),
nearby-entity radius/cap, look step degrees, the arena/kit, and reward weights.

## Verify

- `./gradlew build` — compiles all sources against the real 26.3 jars (EXIT 0).
- The reward computation and observation JSON schema are covered by a
  deterministic check during development; the wire format is exactly the shape
  documented in DESIGN.md.
- End-to-end: `runClient`, `/pvprl start`, run the example client, and watch the
  observation stream + reward respond to combat.

### Movement curriculum

For a non-combat traversal policy, use movement-only mode. It immediately creates
one invulnerable, explicitly targeted mannequin at a random location 12–100 blocks
away, without summoning the configured combat target (for example, a villager),
then replaces the mannequin every 30 seconds. The observation exposes its `relPos`,
`distance`, `yawDiff`, and `pitchDiff`, so the existing aim policy can supply the
directional behavior. Combat and defence requests are mapped to `NOOP`; navigation,
look, sprint, and `JUMP_SPRINT` remain available. The curriculum rewards horizontal
speed, sprinting/sprint-jumping, closing distance, and proximity:

During movement-only training, once sprint is latched, forward remains held through
look and `NOOP` actions. This prevents one-tick policy choices from interrupting a
sprint attempt; the agent can still steer and choose when to jump.
The same input behavior is enabled for standard PvP sessions started with
`/pvprl start`, so combat training can also maintain a sprint across look/`NOOP`
actions until the policy explicitly chooses `SPRINT_OFF`.

```bash
./venv/bin/python3 examples/train_ppo.py --movement-only --fresh --steps 200000 \
  --model pvprl_movement_ppo.zip --tb-name pvp_movement
```

To retain directional behavior from a compatible aim policy, initialize the
movement model from it. This copies the shared action head and the complete
trained network, while only newer action rows start fresh:

```bash
./venv/bin/python3 examples/train_ppo.py --movement-only --fresh --init-from pvprl_aim_ppo.zip \
  --steps 200000 --model pvprl_movement_ppo.zip --tb-name pvp_movement
```

## Status / scope

Client-side control (singleplayer integrated server or permitted multiplayer).
Multi-resolution discrete action space (37 actions). Fine look actions preserve aiming
precision while fast look actions turn at a configurable multiple of the normal step. The `Action` type is a sealed interface so a
continuous mouse-delta variant can be added later; the network layer is keyed by
connection id as the groundwork for self-play.

## License

CC0-1.0.

## Spear and mace duels

A second policy fights with a full kit: netherite spear, sword, axe, density and breach maces,
wind charges, ender pearls, golden apples, a totem and a shield, in netherite armor with
Strength II and Speed II. Nothing about how to use any of it is scripted.

```bash
./venv/bin/python3 examples/train_arsenal.py                 # self-play in a simulator
./venv/bin/python3 examples/train_arsenal.py --evaluate
./venv/bin/python3 examples/arsenal_play.py --opponent YourName --setup
```

`--setup` waits until the named opponent is in the world, then gives both players the same
spear and mace kit. Fight on open, flat ground: the policy does not see blocks.

### What `--setup` changes

`--setup` leaves the fight itself to the policy. It prepares the round.

On that client it:

- puts both players in survival
- clears effects and both inventories
- gives both the spear and mace kit: Protection IV netherite armor with Feather Falling IV
  boots, a totem, and hotbar spear, sword, axe, density mace, breach mace, 64 wind charges,
  16 ender pearls, 16 golden apples, and a shield
- puts eight Strength II splash potions in inventory slots 0–7 and eight Speed II splash
  potions in slots 8–15
- applies Instant Health and Saturation
- sets time to noon and turns natural health regeneration off
- teleports the named opponent 4 blocks east of this player, at this player's current height
- turns off automatic arena resets, so a kill does not spawn a villager or re-equip a sword

`--opponent` is always locked as the target. After a death, and only with `--setup`, play
waits until both players are back, then runs the same kit setup again.

Without `--setup`, play still locks the named opponent and fights with the kit, position,
and game rules already in the world.

The client that runs `--setup` needs command permission. In a two-bot fight, only the host
passes `--setup`.

### Two bots fighting each other

From the project directory, this one command starts the local server, both clients, and
both play processes:

```bash
./fight_bots.sh
```

Each Minecraft client drives its own local player. `arsenal_play.py` talks to one client.
Two trained bots in the same world need two Fabric clients of this mod, two usernames, two
WebSocket ports, and two play processes. A second vanilla Minecraft is not enough.

The host uses `run/` and port `8765`. The second client uses its own game folder, its own
username, and `"port": 8766` in that folder's `config/pvp-rl-env.json`.

Start the host once with `./gradlew runClient` first, so Loom writes the client launch
files. Then start the second client from those same files, with a different username and
game folder. A second `./gradlew runClient` shares `run/` and port `8765`, so both windows
would drive the same player.

To watch the current champion fight itself:

1. Put both players in one world, with command permission for the host.
2. Start `BotHost` on port `8765` and `BotGuest` on port `8766`.
3. Start both mods. `PVPRL_AUTOSTART=1` does this when the client joins a world. Otherwise
   run `/pvprl start noarena` in each window after joining.
4. Start the two play processes. Only the host passes `--setup`:

```bash
./venv/bin/python3 examples/arsenal_play.py --opponent BotGuest --setup \
  --model pvprl_arsenal_best_ppo.zip
./venv/bin/python3 examples/arsenal_play.py --opponent BotHost \
  --url ws://127.0.0.1:8766 --model pvprl_arsenal_best_ppo.zip
```

Prepare the second client folder once:

```bash
mkdir -p run2/config
cp run/config/pvp-rl-env.json run2/config/pvp-rl-env.json
```

Edit `run2/config/pvp-rl-env.json` and set `"port": 8766`.

LAN:

1. Host: `PVPRL_AUTOSTART=1 ./gradlew runClient --args='--username BotHost'`, open the
   world, then Esc → Open to LAN with cheats.
2. Second client: start the guest command in the local server steps, without
   `--quickPlayMultiplayer`, then join that LAN world from the menu as `BotGuest`.
3. Run the two play commands above.

Local server, which both clients can join without opening LAN:

1. Run a Minecraft 26.3 server on `127.0.0.1:25565` with cheats, and op `BotHost` and
   `BotGuest`.
2. Host:

```bash
PVPRL_AUTOSTART=1 ./gradlew runClient \
  --args='--username BotHost --quickPlayMultiplayer 127.0.0.1:25565'
```

3. Second client, after the host launch files exist:

```bash
PVPRL_AUTOSTART=1 java \
  -Dfabric.dli.config="$PWD/.gradle/loom-cache/launch.cfg" \
  -Dfabric.dli.env=client \
  -Dfabric.dli.main=net.fabricmc.loader.impl.launch.knot.KnotClient \
  @"$PWD/build/loom-cache/argFiles/runClient" \
  -XX:StackShadowPages=32 -XstartOnFirstThread \
  --sun-misc-unsafe-memory-access=allow --enable-native-access=ALL-UNNAMED \
  -Dfile.encoding=UTF-8 net.fabricmc.devlaunchinjector.Main \
  --username BotGuest \
  --gameDir "$PWD/run2" \
  --quickPlayMultiplayer 127.0.0.1:25565
```

The second-client command is the same Fabric client `./gradlew runClient` starts. It needs
Java 25, the same Java this project uses.

4. Run the two play commands above.

The world should be open and flat. The policy does not see blocks.

Simulator fights between two zips, with no Minecraft window:

```bash
./venv/bin/python3 examples/h2h_pressure.py pvprl_arsenal_best_ppo.zip pvprl_arsenal_ppo.zip
```

### Kit, potions and the sparring partner

Hotbar: spear, sword, axe, density mace, breach mace, wind charges, ender pearls, golden
apples, shield. A totem of undying is in the offhand. Eight vanilla Strength II and eight vanilla
Speed II splash potions stay in the inventory: the bot swaps one into the held slot, throws it
and swaps the slot back. The bot learns when to do each of these.

`sparring/tank.sc` drives a [Carpet](https://github.com/gnembon/fabric-carpet) fake player
that shields, hits back and eats golden apples. Put the Carpet jar in `run/mods`, copy the
script into `run/saves/<world>/scripts/`, then in game `/tank spawn`, and run:

    ./venv/bin/python3 examples/arsenal_play.py --opponent Tank --setup

`/tank remove` takes it away.

Training scripts, in the order they were run: `./train_drills.sh`, `./train_dynamic.sh`,
`./train_pro.sh`. `examples/exam.py MODEL.zip` prints a success rate for each technique in the
simulator.

Creating `run/record.flag` saves one frame per tick to `run/recording/` until it is removed.
