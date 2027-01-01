package com.pvprl;

import com.mojang.blaze3d.platform.NativeImage;
import net.minecraft.client.CameraType;
import net.minecraft.client.Minecraft;
import net.minecraft.client.Screenshot;

import java.io.File;
import java.io.IOException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Saves the game's own picture, one PNG per tick, while the file {@code record.flag} exists
 * in the game directory. Frames go to {@code recording/}; join them with ffmpeg at 20 fps.
 * Only the game is captured, never the rest of the screen.
 */
final class Recorder {

    private final ExecutorService writer = Executors.newFixedThreadPool(4, r -> {
        Thread thread = new Thread(r, "pvprl-recorder");
        thread.setDaemon(true);
        return thread;
    });
    private final AtomicInteger waiting = new AtomicInteger();
    private int frame;
    private CameraType before;

    void tick(Minecraft mc) {
        boolean on = mc.level != null && new File(mc.gameDirectory, "record.flag").exists();
        if (!on) {
            if (before != null) {
                mc.options.setCameraType(before);
                before = null;
            }
            return;
        }
        File folder = new File(mc.gameDirectory, "recording");
        if (before == null) {
            before = mc.options.getCameraType();
            mc.options.setCameraType(CameraType.THIRD_PERSON_BACK);
            folder.mkdirs();
            frame = 0;
        }
        if (waiting.get() > 30) {
            return;     // the disk is behind: drop a frame rather than fill memory
        }
        File out = new File(folder, String.format("f%06d.png", frame++));
        waiting.incrementAndGet();
        var target = mc.gameRenderer.mainRenderTarget();
        // Half size where the window allows it: full retina frames cannot be written in time.
        int shrink = target.width % 2 == 0 && target.height % 2 == 0 ? 2 : 1;
        Screenshot.takeScreenshot(target, shrink, (NativeImage image) ->
                writer.execute(() -> {
                    try (image) {
                        image.writeToFile(out);
                    } catch (IOException e) {
                        PvpRlEnv.LOGGER.warn("[pvp-rl] could not write {}", out, e);
                    } finally {
                        waiting.decrementAndGet();
                    }
                }));
    }
}
