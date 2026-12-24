// Opt-in remote/lock-safe full-resolution Metal visual capture hook.
// Compiled into target/metal-*-visual via build-visual-bridge.py.
// Completely inactive (zero overhead) unless both WINMAC_VISUAL_SHOT_DIR and
// WINMAC_VISUAL_SHOT_TRIGGER are set to absolute paths.

#include <ctype.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int visual_shot_inited = 0;
static int visual_shot_on = 0;
static char visual_shot_dir_buf[1024];
static char visual_shot_trig_buf[1024];

static int visual_shot_rem = 0;
static int visual_shot_total = 0;
static int visual_shot_stride = 1;
static int visual_shot_skip = 0;
static int visual_shot_idx = 0;
static char visual_shot_label[128];

static dispatch_queue_t visual_shot_io_queue(void)
{
    static dispatch_queue_t q = nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(
            DISPATCH_QUEUE_SERIAL, QOS_CLASS_UTILITY, 0);
        q = dispatch_queue_create("com.winmac.visual-shot", attr);
    });
    return q;
}

static int visual_shot_enabled(void)
{
    if (__builtin_expect(!visual_shot_inited, 0)) {
        const char *d = getenv("WINMAC_VISUAL_SHOT_DIR");
        const char *t = getenv("WINMAC_VISUAL_SHOT_TRIGGER");
        if (d && d[0] == '/' && strlen(d) < sizeof(visual_shot_dir_buf) &&
            t && t[0] == '/' && strlen(t) < sizeof(visual_shot_trig_buf)) {
            strncpy(visual_shot_dir_buf, d, sizeof(visual_shot_dir_buf) - 1);
            visual_shot_dir_buf[sizeof(visual_shot_dir_buf) - 1] = '\0';
            strncpy(visual_shot_trig_buf, t, sizeof(visual_shot_trig_buf) - 1);
            visual_shot_trig_buf[sizeof(visual_shot_trig_buf) - 1] = '\0';
            visual_shot_on = 1;
        }
        visual_shot_inited = 1;
    }
    return visual_shot_on;
}

static int visual_shot_sanitize_label(const char *src, char *dst, size_t cap)
{
    size_t n = 0;
    if (!src || !*src || cap < 2) return 0;
    for (const char *p = src; *p && n + 1 < cap; ++p) {
        unsigned char c = (unsigned char)*p;
        if (isalnum(c) || c == '.' || c == '_' || c == '-') {
            dst[n++] = (char)c;
        }
    }
    dst[n] = '\0';
    if (n == 0 || strstr(dst, "..") != NULL || dst[0] == '.') return 0;
    return 1;
}

// Polls trigger file and advances burst state. Caller must hold submit_lock.
static NSString *visual_shot_next_path(void)
{
    if (!visual_shot_enabled()) return nil;
    if (access(visual_shot_trig_buf, F_OK) == 0) {
        int fd = open(visual_shot_trig_buf, O_RDONLY);
        char buf[256];
        ssize_t n = 0;
        if (fd >= 0) {
            n = read(fd, buf, sizeof(buf) - 1);
            close(fd);
        }
        unlink(visual_shot_trig_buf);
        if (n > 0) {
            buf[n] = '\0';
            char raw_label[128] = {0};
            int burst = 1;
            int stride = 1;
            int fields = sscanf(buf, "%127s %d %d", raw_label, &burst, &stride);
            if (fields >= 1) {
                char clean[97];
                if (visual_shot_sanitize_label(raw_label, clean, sizeof(clean))) {
                    if (burst < 1) burst = 1;
                    if (burst > 16) burst = 16;
                    if (stride < 1) stride = 1;
                    if (stride > 60) stride = 60;
                    strncpy(visual_shot_label, clean, sizeof(visual_shot_label) - 1);
                    visual_shot_label[sizeof(visual_shot_label) - 1] = '\0';
                    visual_shot_rem = burst;
                    visual_shot_total = burst;
                    visual_shot_stride = stride;
                    visual_shot_skip = 0;
                    visual_shot_idx = 0;
                }
            }
        }
    }
    if (visual_shot_rem <= 0) return nil;
    if (visual_shot_skip > 0) {
        visual_shot_skip--;
        return nil;
    }
    NSString *path = nil;
    if (visual_shot_total <= 1) {
        path = [NSString stringWithFormat:@"%s/%s.png", visual_shot_dir_buf, visual_shot_label];
    } else {
        path = [NSString stringWithFormat:@"%s/%s-b%d.png", visual_shot_dir_buf, visual_shot_label, visual_shot_idx];
    }
    visual_shot_rem--;
    visual_shot_idx++;
    visual_shot_skip = visual_shot_stride - 1;
    return path;
}

static id<MTLTexture> visual_shot_make_tex(id<MTLDevice> dev, NSUInteger w, NSUInteger h)
{
    if (!dev || w == 0 || h == 0) return nil;
    if (w > 3840 || h > 2160) {
        double sx = 3840.0 / (double)w;
        double sy = 2160.0 / (double)h;
        double s = sx < sy ? sx : sy;
        w = (NSUInteger)(w * s);
        h = (NSUInteger)(h * s);
        if (w == 0) w = 1;
        if (h == 0) h = 1;
    }
    MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                    width:w
                                                                                   height:h
                                                                                mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageRenderTarget;
    return [dev newTextureWithDescriptor:desc];
}

#if WINMAC_HAVE_MTL4
static void visual_shot_encode_mtl4(
    id<MTL4CommandBuffer> cb,
    id<MTL4ArgumentTable> at_v,
    id<MTL4ArgumentTable> at_f,
    id<MTLTexture> src,
    id<MTLRenderPipelineState> pipe,
    u64 frame_id,
    NSMutableArray *retain_arr,
    NSMutableArray *__strong *unres_arr,
    id<MTLTexture> __strong *out_tex,
    NSString *__strong *out_path) API_AVAILABLE(macos(26.0))
{
    (void)frame_id;
    if (!visual_shot_enabled() || !cb || !src || !pipe || !out_tex || !out_path) return;
    NSString *path = visual_shot_next_path();
    if (!path) return;
    id<MTLTexture> shot_tex = visual_shot_make_tex(device, src.width, src.height);
    if (!shot_tex) {
        fprintf(stderr, "winmac_metal: visual shot alloc failed for %s\n", path.UTF8String);
        return;
    }
    make_resident(shot_tex);
    if (retain_arr) [retain_arr addObject:shot_tex];
    if (unres_arr) {
        if (!*unres_arr) *unres_arr = [NSMutableArray new];
        [*unres_arr addObject:shot_tex];
    }
    MTL4RenderPassDescriptor *spass = [MTL4RenderPassDescriptor new];
    spass.colorAttachments[0].texture = shot_tex;
    spass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    spass.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTL4RenderCommandEncoder> senc = [cb renderCommandEncoderWithDescriptor:spass];
    if (!senc) return;
    [senc setArgumentTable:at_v atStages:MTLRenderStageVertex];
    [senc setArgumentTable:at_f atStages:MTLRenderStageFragment];
    [senc setRenderPipelineState:pipe];
    [at_f setTexture:src.gpuResourceID atIndex:0];
    [senc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [senc endEncoding];
    *out_tex = shot_tex;
    *out_path = path;
}
#endif

static void visual_shot_encode_m3(
    id<MTLCommandBuffer> cb,
    id<MTLFence> fence,
    id<MTLTexture> src,
    id<MTLRenderPipelineState> pipe,
    u64 frame_id,
    id<MTLTexture> __strong *out_tex,
    NSString *__strong *out_path)
{
    (void)frame_id;
    if (!visual_shot_enabled() || !cb || !src || !pipe || !out_tex || !out_path) return;
    NSString *path = visual_shot_next_path();
    if (!path) return;
    id<MTLTexture> shot_tex = visual_shot_make_tex(device, src.width, src.height);
    if (!shot_tex) {
        fprintf(stderr, "winmac_metal: visual shot alloc failed for %s\n", path.UTF8String);
        return;
    }
    MTLRenderPassDescriptor *spass = [MTLRenderPassDescriptor renderPassDescriptor];
    spass.colorAttachments[0].texture = shot_tex;
    spass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    spass.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> senc = [cb renderCommandEncoderWithDescriptor:spass];
    if (!senc) return;
    if (fence) [senc waitForFence:fence beforeStages:MTLRenderStageFragment];
    [senc setRenderPipelineState:pipe];
    [senc setFragmentTexture:src atIndex:0];
    [senc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [senc endEncoding];
    *out_tex = shot_tex;
    *out_path = path;
}

static void visual_shot_finish(id<MTLTexture> tex, NSString *path, u64 frame_id, BOOL ok)
{
    if (!tex || !path || !ok) return;
    NSUInteger w = tex.width;
    NSUInteger h = tex.height;
    NSUInteger row = w * 4;
    NSMutableData *raw = [NSMutableData dataWithLength:row * h];
    if (!raw) return;
    [tex getBytes:raw.mutableBytes
      bytesPerRow:row
       fromRegion:MTLRegionMake2D(0, 0, w, h)
      mipmapLevel:0];
    dispatch_async(visual_shot_io_queue(), ^{
        @autoreleasepool {
            NSBitmapImageRep *rep = [[NSBitmapImageRep alloc]
                initWithBitmapDataPlanes:NULL
                              pixelsWide:(NSInteger)w
                              pixelsHigh:(NSInteger)h
                           bitsPerSample:8
                         samplesPerPixel:4
                                hasAlpha:YES
                                isPlanar:NO
                          colorSpaceName:NSDeviceRGBColorSpace
                             bytesPerRow:(NSInteger)row
                            bitsPerPixel:32];
            if (!rep || !rep.bitmapData) {
                fprintf(stderr, "winmac_metal: visual shot bitmap alloc failed: %s\n", path.UTF8String);
                return;
            }
            const uint8_t *src = (const uint8_t *)raw.bytes;
            uint8_t *dst = rep.bitmapData;
            NSUInteger total = row * h;
            for (NSUInteger i = 0; i < total; i += 4) {
                dst[i] = src[i + 2];
                dst[i + 1] = src[i + 1];
                dst[i + 2] = src[i];
                dst[i + 3] = 255;
            }
            NSData *png = [rep representationUsingType:NSBitmapImageFileTypePNG properties:@{}];
            if (!png) {
                fprintf(stderr, "winmac_metal: visual shot PNG encode failed: %s\n", path.UTF8String);
                return;
            }
            NSString *tmpPath = [path stringByAppendingString:@".tmp"];
            NSError *err = nil;
            if (![png writeToFile:tmpPath options:0 error:&err]) {
                fprintf(stderr, "winmac_metal: visual shot write failed (%s): %s\n",
                        tmpPath.UTF8String, err.localizedDescription.UTF8String ?: "?");
                return;
            }
            if (rename(tmpPath.UTF8String, path.UTF8String) != 0) {
                unlink(tmpPath.UTF8String);
                fprintf(stderr, "winmac_metal: visual shot rename failed: %s\n", path.UTF8String);
                return;
            }
            fprintf(stderr, "winmac_metal: visual shot saved %s (%lux%lu frame=%llu)\n",
                    path.UTF8String, (unsigned long)w, (unsigned long)h, (unsigned long long)frame_id);
        }
    });
}
