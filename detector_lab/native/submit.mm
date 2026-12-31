#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

extern "C" int submit_frames(void *queue_ptr, void *pipeline_ptr,
                             void **inputs, void **outputs, void **shared,
                             int slots, int count, int width, int height,
                             int group, int mode, double *gpu_ms) {
    if (!queue_ptr || !pipeline_ptr || !inputs || !outputs || !shared || !gpu_ms ||
        slots < 1 || count < 1 || width < 1 || height < 1 || group < 32 || group % 32 ||
        mode < 0 || mode > 2) return 1;
    @autoreleasepool {
        @try {
            id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)queue_ptr;
            id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipeline_ptr;
            if (group > pipeline.maxTotalThreadsPerThreadgroup) return 2;
            MTLSize grid = MTLSizeMake(width, height, 1);
            MTLSize threads = MTLSizeMake(32, group / 32, 1);
            NSMutableArray<id<MTLCommandBuffer>> *commands = [NSMutableArray array];
            id<MTLCommandBuffer> command = nil;
            id<MTLComputeCommandEncoder> encoder = nil;
            for (int i = 0; i < count; ++i) {
                if (mode != 2 || i == 0) {
                    command = [queue commandBuffer];
                    if (!command) return 3;
                    encoder = [command computeCommandEncoder];
                    if (!encoder) return 4;
                    [encoder setComputePipelineState:pipeline];
                    for (int j = 0; j < 3; ++j)
                        [encoder setBuffer:(__bridge id<MTLBuffer>)shared[j] offset:0 atIndex:j + 2];
                }
                int slot = i % slots;
                [encoder setBuffer:(__bridge id<MTLBuffer>)inputs[slot] offset:0 atIndex:0];
                [encoder setBuffer:(__bridge id<MTLBuffer>)outputs[slot] offset:0 atIndex:1];
                [encoder dispatchThreads:grid threadsPerThreadgroup:threads];
                if (mode != 2 || i == count - 1) {
                    [encoder endEncoding];
                    [command commit];
                    [commands addObject:command];
                    if (mode == 0) [command waitUntilCompleted];
                }
            }
            [commands.lastObject waitUntilCompleted];
            for (id<MTLCommandBuffer> item in commands)
                if (item.status == MTLCommandBufferStatusError) return 5;
            *gpu_ms = (commands.lastObject.GPUEndTime - commands.firstObject.GPUStartTime) * 1000.0;
            return *gpu_ms > 0 ? 0 : 6;
        } @catch (NSException *exception) {
            return 7;
        }
    }
}
