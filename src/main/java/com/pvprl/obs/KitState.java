package com.pvprl.obs;

import net.minecraft.client.player.LocalPlayer;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.projectile.Projectile;
import net.minecraft.world.item.Item;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;

/**
 * What the spear / mace policy needs to know about one fighter.
 *
 * @param held       main-hand item id; maces are marked #density or #breach
 * @param offhand    registry id of the offhand item
 * @param using      registry id of the item being used, or empty
 * @param useTicks   how long it has been used
 * @param absorption yellow hearts
 * @param fall       fall distance (own player only)
 * @param hotbar     registry ids of the nine hotbar slots (own player only)
 * @param counts     stack sizes of the hotbar slots (own player only)
 * @param cooldowns  remaining share of the shield, pearl and wind charge cooldowns (own only)
 * @param potions    Strength II splash bottles in the inventory (own player only)
 * @param speedPotions Speed II splash bottles in the inventory (own player only)
 * @param pearls     positions of this fighter's pearls in flight, relative to the viewer
 */
public record KitState(String held, String offhand, String using, int useTicks, float absorption,
                       double fall, String[] hotbar, int[] counts, float[] cooldowns,
                       Vec3Dto pearl, boolean burning, int potions, int speedPotions) {

    static KitState of(LivingEntity who, LivingEntity viewer, Iterable<net.minecraft.world.entity.Entity> entities) {
        String[] hotbar = new String[9];
        int[] counts = new int[9];
        float[] cooldowns = new float[3];
        int potions = 0;
        int speedPotions = 0;
        if (who instanceof LocalPlayer local) {
            for (int i = 0; i < 9; i++) {
                ItemStack stack = local.getInventory().getItem(i);
                hotbar[i] = stack.isEmpty() ? "" : name(stack);
                counts[i] = stack.getCount();
            }
            for (int i = 0; i < local.getInventory().getContainerSize(); i++) {
                ItemStack stack = local.getInventory().getItem(i);
                String kind = name(stack);
                if (kind.endsWith("#strength")) {
                    potions += stack.getCount();
                } else if (kind.endsWith("#speed")) {
                    speedPotions += stack.getCount();
                }
            }
            Item[] timed = {Items.SHIELD, Items.ENDER_PEARL, Items.WIND_CHARGE};
            for (int i = 0; i < timed.length; i++) {
                cooldowns[i] = local.getCooldowns().getCooldownPercent(new ItemStack(timed[i]), 0.0f);
            }
        }
        Vec3Dto pearl = null;
        for (var entity : entities) {
            if (entity instanceof Projectile shot && shot.getOwner() == who
                    && entity.getType() == net.minecraft.world.entity.EntityTypes.ENDER_PEARL) {
                pearl = Vec3Dto.of(entity.position().subtract(viewer.position()));
            }
        }
        ItemStack offhand = who.getOffhandItem();
        ItemStack main = who.getMainHandItem();
        String held = main.isEmpty() ? "" : name(main);
        if (main.getItem() == Items.MACE) {
            // Both maces share an id; the wind burst one is the density mace.
            boolean burst = main.getEnchantments().keySet().stream()
                    .anyMatch(e -> e.getRegisteredName().endsWith("wind_burst"));
            held += burst ? "#density" : "#breach";
        }
        return new KitState(held, offhand.isEmpty() ? "" : id(offhand.getItem()),
                who.isUsingItem() ? id(who.getUseItem().getItem()) : "",
                who.isUsingItem() ? who.getTicksUsingItem() : 0,
                who.getAbsorptionAmount(), who.fallDistance, hotbar, counts, cooldowns,
                pearl, who.isOnFire(), potions, speedPotions);
    }

    /** Item id; splash potions are marked with what is in them. */
    public static String name(ItemStack stack) {
        String name = id(stack.getItem());
        if (stack.getItem() == Items.SPLASH_POTION) {
            var contents = stack.get(net.minecraft.core.component.DataComponents.POTION_CONTENTS);
            String potion = contents == null ? ""
                    : contents.potion().map(h -> h.getRegisteredName()).orElse("");
            name += potion.endsWith("strength") ? "#strength"
                    : potion.endsWith("swiftness") ? "#speed" : "";
        }
        return name;
    }

    private static String id(Item item) {
        return net.minecraft.core.registries.BuiltInRegistries.ITEM.getKey(item).toString();
    }
}
