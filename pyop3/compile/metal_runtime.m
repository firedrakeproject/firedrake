#import <Foundation/Foundation.h>
#include <stdint.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void *mgpuModuleLoad(void *data, size_t size) {
    // marks a block of code and asks the system to release
    // the temporary objects created inside it.
    @autoreleasepool {
        // printf("load %zu bytes\n", size);
        // Get the GPU device
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        printf("%s\n", dev.name.UTF8String);

        // MSL text -> library
        // compile the MSL source into a general form that isn't tied to a specific device
        NSError *error = nil;
        NSString *src = [[NSString alloc] initWithBytes:data length:size encoding:NSUTF8StringEncoding];

        MTLCompileOptions *opt = [MTLCompileOptions new];
        opt.languageVersion = MTLLanguageVersion3_0; // must match the version the MSL was built with from SPIR-V
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opt error:&error];

        // library -> function (kernel - the specific function we want to run)
        id<MTLFunction> fn = [lib newFunctionWithName:lib.functionNames[0]]; // the name of the kernel function

        // get the compilation pipeline
        // contains the machine code for this particular device
        id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&error];

        // Convert object to a plain pointer
        // and raise the ref counter by one, so it stays alive
        return (__bridge_retained void *)ps;
    }
    
}
void *mgpuModuleGetFunction(void *module, const char *name) {
    return module;
}
void *mgpuStreamCreate(void) {
    return NULL;
}
void mgpuLaunchKernel(void *function, intptr_t gridX, intptr_t gridY, intptr_t gridZ,
intptr_t blockX, intptr_t blockY, intptr_t blockZ, int32_t smem, void *stream,
void **params, void **extra, size_t nparams) {
    @autoreleasepool {
        // printf("launch, %zu params\n", nparams);
        // params lists 5 entries for each array: pointer, data, offset, count, stride
        // see as_memref in gem.py

        id<MTLComputePipelineState> ps = (__bridge id<MTLComputePipelineState>) function;
        id<MTLDevice> dev = ps.device;

        id<MTLCommandQueue> queue = [dev newCommandQueue]; // work waiting to run on the GPU
        id<MTLCommandBuffer> cmd = [queue commandBuffer]; // one batch of work to send to the GPU
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder]; // the obj that writes the compute commands into the cmd buffer

        // Record the kernel launch
        [enc setComputePipelineState:ps];

        // Hand arguments to the kernel
        int n_arrays = (nparams - 1) / 5;
        // bind number of cells params[0] to kernel argument 0
        [enc setBytes:params[0] length:8 atIndex:0];

        // Metal arrays for a maximum of 31 buffers
        void *host[31]; // record the address of array i on the host
        id<MTLBuffer> bufs[31]; // copy of array i on the device

        // This is hard-coded for a specific layout of params (kernel args)
        // a single number (no. of cells) followed by arrays with 4-byte elements.
        for (int i = 0; i < n_arrays; i++) {
            void **array = params + 1 + 5*i; // address where the array's five entries begin
            char *data = *(char **)array[1];
            int64_t offset = *(int64_t *)array[2]; // number of elements to skip
            int64_t count = *(int64_t *)array[3]; // number of elements in the array
            host[i] = data + 4*offset; // assuming each element occupies 32 bits -> 4 bytes
            bufs[i] = [dev newBufferWithBytes:host[i] length:4*count options:MTLResourceStorageModeShared];
            // bind buffers to the kernel argument slots
            [enc setBuffer:bufs[i] offset:0 atIndex:i+1];
            
        }

        // Launch threads
        [enc dispatchThreadgroups:MTLSizeMake(gridX, gridY, gridZ) threadsPerThreadgroup:MTLSizeMake(blockX, blockY, blockZ)];

        // done recording
        [enc endEncoding];

        // run
        [cmd commit];
        [cmd waitUntilCompleted];

        // Copy the results back
        // is the output always the last array?
        // int out = n_arrays - 1;
        // memcpy(host[out], bufs[out].contents, bufs[out].length);

        for (int i = 0; i < n_arrays; i++) {
            memcpy(host[i], bufs[i].contents, bufs[i].length);
        }
    }
}   
void mgpuStreamSynchronize(void *stream) {
    // wait for the GPU to finish
    // already done in mgpuLaunchKernel
}
void mgpuStreamDestroy(void *stream) {
    // delete the queue
    // no queue to delete if mgpuStreamCreate returns NULL
    // the only queue that gets created is in mgpuLaunchKernel
    // and it is freed by ARC (Automatic Reference Counting)
}
void mgpuModuleUnload(void *module) {
    // free the kernel
    // already done by the sysetm
}