package com.pvprl.action;

import net.minecraft.world.inventory.ContainerInput;
import com.pvprl.config.Config;
import com.pvprl.net.Protocol;
import com.pvprl.obs.KitState;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.network.protocol.game.ServerboundPlayerActionPacket;
import net.minecraft.network.protocol.game.ServerboundPunchPacket;
import net.minecraft.client.Minecraft;
import net.minecraft.client.Options;
import net.minecraft.client.player.LocalPlayer;
import net.minecraft.world.InteractionHand;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.item.Item;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;
import net.minecraft.world.item.component.SwingAnimation;
import net.minecraft.world.phys.EntityHitResult;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * Applies {@link Action}s to the controlled client player.
 *
 * <p>This is the single place in the mod that writes player/input state. Rather than
 * reimplement combat, it drives the game's own {@link KeyMapping}s (attack/use/movement)
 * and sets look rotation directly, so vanilla tick logic performs the actual swings,
 * blocks and movement. That keeps behaviour correct across game updates and localizes any
 * future API change to this class.</p>
 *
 * <p>Must be called on the client main thread (end-of-tick). An action can be held for a
 * number of ticks; held movement keys are released automatically when the hold expires.</p>
 */
public final class ActionExecutor {

    private static final Logger LOGGER = LoggerFactory.getLogger("pvp-rl-env/action");

    private DiscreteAction active = DiscreteAction.NOOP;
    private int holdTicksRemaining = 0;
    private boolean sprintLatched = false;
    private boolean crouchLatched = false;
    /**
     * JUMP_SPRINT / JUMP_ATTACK must already be sprinting on the ground before the jump,
     * or Minecraft treats it as a normal walk-jump. When the agent requests a sprint-jump
     * from standstill, we hold forward+sprint for a wind-up tick (or more) and only then
     * pulse jump once {@link LocalPlayer#isSprinting()} is true.
     */
    private boolean pendingSprintJump = false;
    /** Ticks spent waiting for sprint before giving up on a pending sprint-jump. */
    private int sprintJumpWindupTicks = 0;
    private static final int MAX_SPRINT_JUMP_WINDUP_TICKS = 10;
    /** True while we are actively driving inputs; when false we leave the keyboard alone. */
    private boolean driving = false;
    /** Charge level of the most recent swing (-1 = none since last consumed). */
    private float lastAttackStrength = -1.0f;
    /** Latched while the agent is actively eating (EAT action). Released when use completes. */
    private boolean eatingLatched = false;
    /** True once vanilla {@code isUsingItem} has been observed during the current eat latch. */
    private boolean eatUseStarted = false;
    /** True if the eating animation completed since the last consume call. */
    private boolean eatCompleted = false;
    /**
     * When true (survival flee curriculum at low HP), attack inputs are stripped so the
     * agent cannot farm combat rewards on the passive armor stand.
     */
    private boolean suppressAttacks = false;
    /** Movement curriculum holds forward continuously while its sprint latch is active. */
    private boolean holdForwardWhileSprinting;
    /**
     * Absolute pitch clamp in degrees applied after every look step. Minecraft allows
     * ±90°; sword PvP sight training clamps tighter so the agent cannot stare at the
     * sky or ground. {@code 90} restores the vanilla full range.
     */
    private float maxPitchDegrees = 90.0f;
    /** Default PvP / aim-gated pitch clamp (eye-level band with room to track a torso). */
    public static final float PVP_MAX_PITCH_DEGREES = 40.0f;

    /** Largest continuous view turn accepted per tick, in degrees on either axis. */
    private static final float MAX_TURN_DEGREES = 90.0f;
    private float pendingYaw;
    private float pendingPitch;

    /** Raw key mode: bit 0 forward, 1 back, 2 left, 3 right, 4 jump, 5 sprint, 6 attack. */
    private int keyMask = -1;
    private boolean keyAttackPending;
    private int keySlot = Protocol.NO_SLOT;
    private int missTicks;

    /** Drives the keys exactly as given, or returns to named actions when negative. */
    public void keys(int mask) {
        keys(mask, Protocol.NO_SLOT);
    }

    /**
     * As {@link #keys(int)}. With a slot (0-8, or -1 to keep) the full-kit controls apply:
     * bit 7 holds the use button, bit 8 swaps hands, and clicks go through the game's own
     * handlers so spears, shields and items behave as for a human.
     */
    public void keys(int mask, int slot) {
        keyMask = mask;
        keySlot = slot;
        keyAttackPending = mask >= 0 && (mask & 64) != 0;
    }

    /** Queues a one-off view turn (degrees) to apply on the next tick. */
    public void turn(float yaw, float pitch) {
        pendingYaw = clampTurn(yaw);
        pendingPitch = clampTurn(pitch);
    }

    private static float clampTurn(float degrees) {
        return Float.isFinite(degrees)
                ? Math.max(-MAX_TURN_DEGREES, Math.min(MAX_TURN_DEGREES, degrees)) : 0.0f;
    }

    /**
     * Requests an action, replacing any currently held one. This also takes control of the
     * input bindings until the hold expires (and any sprint/crouch latch clears).
     *
     * @param action    the action to apply
     * @param holdTicks number of ticks to hold movement inputs (clamped to >= 1)
     */
    public void request(DiscreteAction action, int holdTicks) {
        DiscreteAction resolved = action == null ? DiscreteAction.NOOP : action;
        if (suppressAttacks && resolved.attack) {
            // Keep locomotion / look from composite attack actions; drop the swing only.
            resolved = stripAttack(resolved);
        }
        this.active = resolved;
        this.holdTicksRemaining = Math.max(1, holdTicks);
        this.driving = true;
    }

    /** Enables/disables attack suppression for the survival flee curriculum. */
    public void setSuppressAttacks(boolean suppressAttacks) {
        this.suppressAttacks = suppressAttacks;
    }

    /** @return whether attack inputs are currently suppressed. */
    public boolean suppressAttacks() {
        return suppressAttacks;
    }

    /** Keeps forward input held during a sprint attempt in movement-only training. */
    public void setHoldForwardWhileSprinting(boolean enabled) {
        holdForwardWhileSprinting = enabled;
    }

    /**
     * Clamps look pitch to {@code ±maxPitchDegrees} (1..90). Use
     * {@link #PVP_MAX_PITCH_DEGREES} for sight/flee-aim training, or {@code 90} to
     * restore the full Minecraft range.
     */
    public void setMaxPitchDegrees(float maxPitchDegrees) {
        this.maxPitchDegrees = Math.max(1.0f, Math.min(90.0f, Math.abs(maxPitchDegrees)));
    }

    /** @return current absolute pitch clamp in degrees. */
    public float maxPitchDegrees() {
        return maxPitchDegrees;
    }

    /** Maps an attacking discrete action to its non-attack locomotion/look equivalent. */
    private static DiscreteAction stripAttack(DiscreteAction a) {
        return switch (a) {
            case ATTACK -> DiscreteAction.NOOP;
            case FORWARD_ATTACK -> DiscreteAction.FORWARD;
            case JUMP_ATTACK -> DiscreteAction.JUMP;
            case STRAFE_LEFT_ATTACK -> DiscreteAction.STRAFE_LEFT;
            case STRAFE_RIGHT_ATTACK -> DiscreteAction.STRAFE_RIGHT;
            case FORWARD_STRAFE_LEFT_ATTACK -> DiscreteAction.STRAFE_LEFT;
            case FORWARD_STRAFE_RIGHT_ATTACK -> DiscreteAction.STRAFE_RIGHT;
            default -> a.attack ? DiscreteAction.NOOP : a;
        };
    }

    /** @return the most recently requested action, for diagnostics only. */
    public DiscreteAction activeAction() {
        return active;
    }

    /**
     * Drives the currently active action for one tick. Call once per client tick.
     *
     * <p>Critically, when there is no active action and no sprint/crouch latch, this method
     * does nothing — it does <em>not</em> force the movement keys to {@code false}. That lets
     * a human keep playing normally when no agent is sending actions; the executor only
     * touches the keyboard while it is actually driving.</p>
     *
     * @param mc  the Minecraft client
     * @param cfg active configuration (look step size)
     */
    public void tick(Minecraft mc, Config cfg) {
        LocalPlayer player = mc.player;
        Options opt = mc.options;
        if (player == null || opt == null) {
            return;
        }

        boolean holdActive = holdTicksRemaining > 0;
        if (missTicks > 0) {
            missTicks--;
        }
        if (keyMask >= 0 && holdActive) {
            return;     // driven from startTick
        }
        boolean latched = sprintLatched || crouchLatched || pendingSprintJump || eatingLatched;

        // Idle: nothing to drive. Release once (to clear any lingering press) then stay out
        // of the way so the human player retains full control of the keyboard.
        if (!holdActive && !latched) {
            if (driving) {
                releaseAll(mc);
            }
            return;
        }

        DiscreteAction a = holdActive ? active : DiscreteAction.NOOP;

        // Start / continue the combined find-apple+eat latch before gating other inputs.
        boolean eatRequested = active == DiscreteAction.EAT || active == DiscreteAction.SWAP_TO_FOOD;
        if (eatRequested) {
            swapToFood(player);
            eatingLatched = true;
            crouchLatched = false;
        }

        // While eating: only locomotion (move / jump / sprint) is applied. Look, attack,
        // crouch, and re-triggered EAT are treated as NOOP so the use animation
        // is not cancelled — the agent can still flee while finishing the apple.
        boolean eating = eatingLatched;

        // Sprint latch (sticky until explicitly toggled off by agent).
        switch (a.sprint) {
            case ON -> sprintLatched = true;
            case OFF -> {
                sprintLatched = false;
                pendingSprintJump = false;
                sprintJumpWindupTicks = 0;
            }
            case NONE -> { /* keep latch */ }
        }
        // Queue a true sprint-jump: jump is deferred until sprint is already active.
        if (a.jump && a.sprint == DiscreteAction.Sprint.ON) {
            if (!pendingSprintJump) {
                sprintJumpWindupTicks = 0;
            }
            pendingSprintJump = true;
            sprintLatched = true;
        }

        // Forward actions always run. In movement training, a latched sprint also
        // keeps W held through look/noop actions so the agent cannot interrupt its run.
        boolean forceForward = holdForwardWhileSprinting && sprintLatched;
        boolean forward = a.forward || pendingSprintJump || forceForward;
        boolean back = a.back && !forceForward;
        boolean wasSprinting = player.isSprinting();
        boolean sprinting = sprintLatched || forward;
        opt.keySprint.setDown(sprinting);
        player.setSprinting(sprinting);

        // Jump only once already sprinting on the ground; otherwise this tick is wind-up.
        boolean jump = a.jump;
        if (pendingSprintJump) {
            if (player.onGround() && wasSprinting) {
                jump = true;
                pendingSprintJump = false;
                sprintJumpWindupTicks = 0;
            } else if (!player.onGround()) {
                jump = false;
                pendingSprintJump = false;
                sprintJumpWindupTicks = 0;
            } else if (++sprintJumpWindupTicks > MAX_SPRINT_JUMP_WINDUP_TICKS) {
                // Sprint never engaged (hunger, collision, etc.) — abandon rather than stall.
                jump = false;
                pendingSprintJump = false;
                sprintJumpWindupTicks = 0;
            } else {
                jump = false;
            }
        }

        // Movement keys stay available during eating.
        opt.keyUp.setDown(forward);
        opt.keyDown.setDown(back);
        opt.keyLeft.setDown(a.left);
        opt.keyRight.setDown(a.right);
        opt.keyJump.setDown(jump);

        if (!eating && (pendingYaw != 0.0f || pendingPitch != 0.0f)) {
            player.setYRot(player.getYRot() + pendingYaw);
            player.setXRot(Math.max(-maxPitchDegrees,
                    Math.min(maxPitchDegrees, player.getXRot() + pendingPitch)));
        }
        pendingYaw = 0.0f;
        pendingPitch = 0.0f;

        if (!eating) {
            // Crouch latch (sticky until explicitly toggled off by agent).
            switch (a.crouch) {
                case ON -> crouchLatched = true;
                case OFF -> crouchLatched = false;
                case NONE -> { /* keep latch */ }
            }
        }
        opt.keyShift.setDown(crouchLatched);
        player.setShiftKeyDown(crouchLatched);

        if (eating) {
            // Keep right-click held until vanilla finishes the eat animation.
            // Movement keys above stay live; look/attack/crouch are NOOP'd.
            opt.keyUse.setDown(true);
            if (mc.gameMode != null && !player.isUsingItem()) {
                mc.gameMode.useItem(player, InteractionHand.MAIN_HAND);
            }
            if (player.isUsingItem()) {
                eatUseStarted = true;
            } else if (eatUseStarted) {
                // Animation finished after a real use — survival success signal.
                eatCompleted = true;
                eatingLatched = false;
                eatUseStarted = false;
                opt.keyUse.setDown(false);
            } else if (!eatRequested) {
                // Never started (no apple / interrupted before use) — drop latch quietly.
                eatingLatched = false;
                opt.keyUse.setDown(false);
            }
        } else {
            opt.keyUse.setDown(false);
            if (player.isUsingItem() && mc.gameMode != null) {
                mc.gameMode.releaseUsingItem(player);
            }

            // Attack: when the AI commands an attack, execute vanilla melee swing.
            if (a.attack) {
                opt.keyUse.setDown(false);
                if (player.isUsingItem() && mc.gameMode != null) {
                    mc.gameMode.releaseUsingItem(player);
                }
                performAttack(mc, player);
            }

            // Look rotation: completely driven by the agent's actions.
            if (a.lookYawSign != 0 || a.lookPitchSign != 0) {
                float step = switch (a.lookSpeed) {
                    case FINE -> (float) cfg.fineLookStepDegrees();
                    case FAST -> (float) (cfg.lookStepDegrees() * cfg.fastLookMultiplier());
                    case NORMAL -> (float) cfg.lookStepDegrees();
                };
                player.setYRot(player.getYRot() + a.lookYawSign * step);
                float newPitch = player.getXRot() + a.lookPitchSign * step;
                player.setXRot(Math.max(-maxPitchDegrees, Math.min(maxPitchDegrees, newPitch)));
            } else if (maxPitchDegrees < 90.0f) {
                // Snap back if something else (reset / teleport) left pitch out of band.
                float pitch = player.getXRot();
                if (pitch < -maxPitchDegrees || pitch > maxPitchDegrees) {
                    player.setXRot(Math.max(-maxPitchDegrees, Math.min(maxPitchDegrees, pitch)));
                }
            }
        }

        if (holdTicksRemaining > 0) {
            holdTicksRemaining--;
        }
    }

    /**
     * Key mode runs before the game's own tick, like a human's input, so a key pressed in
     * reply to an observation moves the player on the very next tick.
     */
    public void startTick(Minecraft mc) {
        if (keyMask >= 0 && holdTicksRemaining > 0 && mc.player != null && mc.options != null) {
            tickKeys(mc, mc.player, mc.options);
        }
    }

    /**
     * Presses keys and lets vanilla decide what they do: sprint is never forced, so
     * techniques that depend on releasing forward behave as they do for a human.
     */
    private void tickKeys(Minecraft mc, LocalPlayer player, Options opt) {
        if (player.isDeadOrDying()) {
            player.respawn();
            return;
        }
        opt.keyUp.setDown((keyMask & 1) != 0);
        opt.keyDown.setDown((keyMask & 2) != 0);
        opt.keyLeft.setDown((keyMask & 4) != 0);
        opt.keyRight.setDown((keyMask & 8) != 0);
        opt.keyJump.setDown((keyMask & 16) != 0);
        opt.keySprint.setDown((keyMask & 32) != 0);
        if (keySlot != Protocol.NO_SLOT) {
            tickKit(mc, player, opt);
            holdTicksRemaining--;
            return;
        }
        player.setYRot(player.getYRot() + pendingYaw);
        player.setXRot(Math.max(-90.0f, Math.min(90.0f, player.getXRot() + pendingPitch)));
        pendingYaw = 0.0f;
        pendingPitch = 0.0f;
        if (keyAttackPending && missTicks == 0) {
            // Pick again: the view has just turned and the game's own crosshair is stale.
            Entity target = player.raycastHitResult(1.0f, player) instanceof EntityHitResult hit
                    ? hit.getEntity() : null;
            lastAttackStrength = player.getAttackStrengthScale(0.0f);
            punch(player);
            if (target != null && isAttackable(target, player) && mc.gameMode != null) {
                mc.gameMode.attack(player, target);
            } else {
                // Same penalty as a human's missed click.
                player.resetAttackStrengthTicker();
                missTicks = 10;
            }
        }
        keyAttackPending = false;
        holdTicksRemaining--;
    }

    private int potionSlot = -1;
    private int potionFrom;
    private int busyTicks;

    /** Hotbar, hands, view and mouse buttons for the full kit, in the game's own order. */
    private void tickKit(Minecraft mc, LocalPlayer player, Options opt) {
        player.setYRot(player.getYRot() + pendingYaw);
        player.setXRot(Math.max(-90.0f, Math.min(90.0f, player.getXRot() + pendingPitch)));
        pendingYaw = 0.0f;
        pendingPitch = 0.0f;
        // Pick the target after turning but before the hotbar changes, as the game does:
        // switching from the spear and clicking at once keeps the spear's reach.
        mc.hitResult = player.raycastHitResult(1.0f, player);
        if (keySlot >= 0 && keySlot < 9) {
            // Changing items lets go of the one in use (a spear charge), so a click can follow.
            if (keySlot != player.getInventory().getSelectedSlot() && player.isUsingItem()
                    && player.getUsedItemHand() == InteractionHand.MAIN_HAND && mc.gameMode != null) {
                mc.gameMode.releaseUsingItem(player);
            }
            player.getInventory().setSelectedSlot(keySlot);
        }
        keySlot = -1;
        if ((keyMask & 256) != 0 && player.connection != null) {
            player.connection.send(new ServerboundPlayerActionPacket(
                    ServerboundPlayerActionPacket.Action.SWAP_ITEM_WITH_OFFHAND,
                    BlockPos.ZERO, Direction.DOWN));
        }
        keyMask &= ~256;
        // Bits 9 and 10: borrow a strength or speed bottle into the held slot, or put it back.
        if ((keyMask & (512 | 1024)) != 0 && busyTicks == 0) {
            swapPotion(mc, player, (keyMask & 512) != 0 ? "#strength" : "#speed");
        }
        keyMask &= ~(512 | 1024);
        boolean busy = busyTicks > 0;
        if (busy) {
            busyTicks--;
            keyAttackPending = false;      // no clicking in the middle of an inventory swap
        }
        boolean use = (keyMask & 128) != 0 && !busy;
        opt.keyUse.setDown(use);
        if (!use && player.isUsingItem() && mc.gameMode != null) {
            mc.gameMode.releaseUsingItem(player);
        }
        if (keyAttackPending && !player.isUsingItem()) {
            lastAttackStrength = player.getAttackStrengthScale(0.0f);
            click(mc, player);
        }
        keyAttackPending = false;
        if (use && !player.isUsingItem() && rightClickDelay(mc) == 0) {
            invoke(mc, "startUseItem");
        }
    }

    private int clicks, onTarget, menuClicks;

    /**
     * One left click through the game's own handling. While any menu is open the game holds
     * {@code missTime} at 10000, which silently drops every click (wind charges and potions still
     * work), so that hold is lifted: the bot does not use the menu.
     */
    private void click(Minecraft mc, LocalPlayer player) {
        try {
            Field f = Minecraft.class.getDeclaredField("missTime");
            f.setAccessible(true);
            if (f.getInt(mc) > 10) {
                f.setInt(mc, 0);
                menuClicks++;
            }
        } catch (ReflectiveOperationException e) {
            LOGGER.warn("could not read missTime", e);
        }
        if (mc.hitResult instanceof EntityHitResult) {
            onTarget++;
        }
        invoke(mc, "startAttack");
        if (++clicks == 40) {
            LOGGER.info("[pvp-rl] last 40 clicks: {} on a player or mob, {} with a menu open", onTarget, menuClicks);
            clicks = onTarget = menuClicks = 0;
        }
    }

    /** Forgets which hotbar slot holds the potion (a fresh kit has it in the inventory). */
    public void resetPotionSlot() {
        potionSlot = -1;
        busyTicks = 0;
    }

    /** Potions are kept in the first inventory slot; this is what a number key does there. */
    private void swapPotion(Minecraft mc, LocalPlayer player, String kind) {
        int slot = potionSlot;
        if (slot < 0) {
            potionFrom = -1;
            for (int i = 9; i < 36 && potionFrom < 0; i++) {
                if (KitState.name(player.getInventory().getItem(i)).endsWith(kind)) {
                    potionFrom = i;
                }
            }
            if (potionFrom < 0) {
                return;                    // none left
            }
            slot = player.getInventory().getSelectedSlot();
            potionSlot = slot;
        } else {
            potionSlot = -1;
        }
        // Puts the borrowed slot's old item back where the bottle came from.
        mc.gameMode.handleContainerInput(player.inventoryMenu.containerId, potionFrom, slot,
                ContainerInput.SWAP, player);
        busyTicks = 4;
    }

    private static void invoke(Minecraft mc, String name) {
        try {
            Method method = Minecraft.class.getDeclaredMethod(name);
            method.setAccessible(true);
            method.invoke(mc);
        } catch (ReflectiveOperationException e) {
            throw new IllegalStateException("Minecraft." + name + " is not callable", e);
        }
    }

    private static int rightClickDelay(Minecraft mc) {
        try {
            Field field = Minecraft.class.getDeclaredField("rightClickDelay");
            field.setAccessible(true);
            return field.getInt(mc);
        } catch (ReflectiveOperationException e) {
            throw new IllegalStateException("Minecraft.rightClickDelay is not readable", e);
        }
    }

    /**
     * Drives the currently active action for one tick.
     * Deprecated overload retained for backwards compatibility; target is no longer used for auto-aim.
     *
     * @param mc     the Minecraft client
     * @param cfg    active configuration
     * @param target unused (auto-aim cursor lock removed)
     */
    public void tick(Minecraft mc, Config cfg, LivingEntity target) {
        tick(mc, cfg);
    }

    /**
     * Releases all driven inputs. Used on stop/reset so no key stays stuck down.
     *
     * @param mc the Minecraft client
     */
    public void releaseAll(Minecraft mc) {
        Options opt = mc.options;
        if (opt == null) {
            return;
        }
        opt.keyUp.setDown(false);
        opt.keyDown.setDown(false);
        opt.keyLeft.setDown(false);
        opt.keyRight.setDown(false);
        opt.keyJump.setDown(false);
        opt.keySprint.setDown(false);
        opt.keyShift.setDown(false);
        opt.keyUse.setDown(false);
        opt.keyAttack.setDown(false);
        if (mc.gameMode != null && mc.player != null && mc.player.isUsingItem()) {
            mc.gameMode.releaseUsingItem(mc.player);
        }
        active = DiscreteAction.NOOP;
        holdTicksRemaining = 0;
        sprintLatched = false;
        crouchLatched = false;
        pendingSprintJump = false;
        sprintJumpWindupTicks = 0;
        eatingLatched = false;
        eatUseStarted = false;
        eatCompleted = false;
        driving = false;
        keyMask = -1;
        keyAttackPending = false;
        missTicks = 0;
        pendingYaw = 0.0f;
        pendingPitch = 0.0f;
    }

    /**
     * Performs a melee attack adhering strictly to vanilla Minecraft mechanics.
     *
     * <p>The swing is performed whenever commanded (no hardcoded weapon-cooldown gate),
     * allowing the agent to discover optimal cooldown timing through rewards/penalties.
     * Attacks only hit entities directly under the crosshair within reach (vanilla pick);
     * no artificial aimbot or cone-expansion algorithms are used.</p>
     */
    private void performAttack(Minecraft mc, LocalPlayer player) {
        if (mc.gameMode == null) {
            return;
        }
        float charge = player.getAttackStrengthScale(0.0f);
        lastAttackStrength = charge;
        punch(player);

        Entity target = mc.crosshairPickEntity;
        if (target != null && isAttackable(target, player)) {
            mc.gameMode.attack(player, target);
        }
    }

    private static float wrapDegrees(float deg) {
        float d = deg % 360.0f;
        if (d >= 180.0f) {
            d -= 360.0f;
        }
        if (d < -180.0f) {
            d += 360.0f;
        }
        return d;
    }

    /**
     * Returns the attack-strength charge of the most recent swing performed since the last
     * call, or {@code -1} if no attack happened. Consuming resets the record so each swing is
     * counted once.
     *
     * @return charge in [0,1] of the last swing, or -1 if none since the previous call
     */
    public float consumeAttackStrength() {
        float s = lastAttackStrength;
        lastAttackStrength = -1.0f;
        return s;
    }

    /**
     * Selects the hotbar slot containing a golden apple (regular or enchanted), giving
     * preference to the currently selected slot if it already holds one. If no golden apple
     * is found in the hotbar, the slot is left unchanged.
     *
     * @param player the controlled local player
     */
    private void swapToFood(LocalPlayer player) {
        var inventory = player.getInventory();
        int currentSlot = inventory.getSelectedSlot();
        // Already holding food?
        if (isGoldenApple(inventory.getItem(currentSlot))) {
            return;
        }
        for (int i = 0; i < 9; i++) {
            if (isGoldenApple(inventory.getItem(i))) {
                inventory.setSelectedSlot(i);
                // Sync the hotbar change to the server so the item is actually held.
                player.connection.send(
                        new net.minecraft.network.protocol.game.ServerboundSetCarriedItemPacket(i));
                return;
            }
        }
        LOGGER.warn("[pvp-rl] EAT: no golden apple found in hotbar");
    }

    private static boolean isGoldenApple(ItemStack stack) {
        if (stack == null || stack.isEmpty()) {
            return false;
        }
        Item item = stack.getItem();
        return item == Items.GOLDEN_APPLE || item == Items.ENCHANTED_GOLDEN_APPLE;
    }

    /**
     * Returns whether the eating animation completed since the last call, resetting the flag.
     * Used by the reward/episode layer to detect a successful golden apple consumption.
     *
     * @return {@code true} if eating finished since the last consume
     */
    public boolean consumeEatCompleted() {
        boolean val = eatCompleted;
        eatCompleted = false;
        return val;
    }

    private static boolean isAttackable(Entity e, LocalPlayer self) {
        return e instanceof LivingEntity && e != self && e.isAlive();
    }

    /**
     * @param mc the Minecraft client
     * @return {@code true} if the crosshair is currently on an attackable living entity — the
     *         exact condition under which {@link #performAttack} would land a hit. Used by the
     *         reward layer to directly reward precise aiming.
     */
    public static boolean isCrosshairOnTarget(Minecraft mc) {
        return mc.player != null && isAttackable(mc.crosshairPickEntity, mc.player);
    }
    /**
     * Swings the arm where everyone can see it. The attack packet alone shows nothing to other
     * players: vanilla reports the swing to the server separately.
     */
    private static void punch(LocalPlayer player) {
        player.swing(InteractionHand.MAIN_HAND, SwingAnimation.DEFAULT, false);
        if (player.connection != null) {
            player.connection.send(ServerboundPunchPacket.INSTANCE);
        }
    }

}
