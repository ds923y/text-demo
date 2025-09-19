import { mat4, vec3 } from 'wgpu-matrix';

import {
  cubeVertexArray,
  cubeVertexSize,
  cubeUVOffset,
  cubePositionOffset,
  cubeVertexCount,
} from '../../meshes/cube';
import { MsdfTextRenderer } from './msdfText';

import basicVertWGSL from '../../shaders/basic.vert.wgsl';
import vertexPositionColorWGSL from '../../shaders/vertexPositionColor.frag.wgsl';
import { quitIfWebGPUNotAvailable, quitIfLimitLessThan } from '../util';

class TextRenderingMsdfDemo {
  private canvas: HTMLCanvasElement;
  private device: GPUDevice;
  private context: GPUCanvasContext;
  private textRenderer: MsdfTextRenderer;
  private font: any;
  private verticesBuffer: GPUBuffer;
  private pipeline: GPURenderPipeline;
  private depthTexture: GPUTexture;
  private uniformBuffer: GPUBuffer;
  private uniformBindGroup: GPUBindGroup;
  private renderPassDescriptor: GPURenderPassDescriptor;
  private projectionMatrix: mat4;
  private modelViewProjectionMatrix: mat4;
  private textTransforms: mat4[];
  private text: any[];
  private titleText: any;
  private largeText: any;
  private startTime: number;
  private presentationFormat: GPUTextureFormat;
  private depthFormat: GPUTextureFormat;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.startTime = Date.now();
    this.depthFormat = 'depth24plus';
  }

  async initialize(): Promise<void> {
    await this.setupWebGPU();
    await this.setupTextRenderer();
    this.setupGeometry();
    this.setupPipeline();
    this.setupBuffers();
    this.setupText();
    this.setupRenderPass();
  }

  private async setupWebGPU(): Promise<void> {
    const adapter = await navigator.gpu?.requestAdapter({
      featureLevel: 'compatibility',
    });
    const limits: Record<string, GPUSize32> = {};
    quitIfLimitLessThan(adapter, 'maxStorageBuffersInFragmentStage', 1, limits);
    quitIfLimitLessThan(adapter, 'maxStorageBuffersInVertexStage', 2, limits);
    this.device = await adapter?.requestDevice({
      requiredLimits: limits,
    });
    quitIfWebGPUNotAvailable(adapter, this.device);

    this.context = this.canvas.getContext('webgpu') as GPUCanvasContext;

    const devicePixelRatio = window.devicePixelRatio || 1;
    this.canvas.width = this.canvas.clientWidth * devicePixelRatio;
    this.canvas.height = this.canvas.clientHeight * devicePixelRatio;
    this.presentationFormat = navigator.gpu.getPreferredCanvasFormat();

    this.context.configure({
      device: this.device,
      format: this.presentationFormat,
    });
  }

  private async setupTextRenderer(): Promise<void> {
    this.textRenderer = new MsdfTextRenderer(
      this.device,
      this.presentationFormat,
      this.depthFormat
    );
    this.font = await this.textRenderer.createFont(
      new URL(
        '../../assets/font/ya-hei-ascii-msdf.json',
        import.meta.url
      ).toString()
    );
  }

  private getTextTransform(
    position: [number, number, number],
    rotation?: [number, number, number]
  ): mat4 {
    const textTransform = mat4.create();
    mat4.identity(textTransform);
    mat4.translate(textTransform, position, textTransform);
    if (rotation && rotation[0] != 0) {
      mat4.rotateX(textTransform, rotation[0], textTransform);
    }
    if (rotation && rotation[1] != 0) {
      mat4.rotateY(textTransform, rotation[1], textTransform);
    }
    if (rotation && rotation[2] != 0) {
      mat4.rotateZ(textTransform, rotation[2], textTransform);
    }
    return textTransform;
  }

  private setupGeometry(): void {
    this.verticesBuffer = this.device.createBuffer({
      size: cubeVertexArray.byteLength,
      usage: GPUBufferUsage.VERTEX,
      mappedAtCreation: true,
    });
    new Float32Array(this.verticesBuffer.getMappedRange()).set(cubeVertexArray);
    this.verticesBuffer.unmap();
  }

  private setupPipeline(): void {
    this.pipeline = this.device.createRenderPipeline({
      layout: 'auto',
      vertex: {
        module: this.device.createShaderModule({
          code: basicVertWGSL,
        }),
        buffers: [
          {
            arrayStride: cubeVertexSize,
            attributes: [
              {
                // position
                shaderLocation: 0,
                offset: cubePositionOffset,
                format: 'float32x4',
              },
              {
                // uv
                shaderLocation: 1,
                offset: cubeUVOffset,
                format: 'float32x2',
              },
            ],
          },
        ],
      },
      fragment: {
        module: this.device.createShaderModule({
          code: vertexPositionColorWGSL,
        }),
        targets: [
          {
            format: this.presentationFormat,
          },
        ],
      },
      primitive: {
        // Backface culling since the cube is solid piece of geometry.
        // Faces pointing away from the camera will be occluded by faces
        // pointing toward the camera.
        cullMode: 'back',
      },

      // Enable depth testing so that the fragment closest to the camera
      // is rendered in front.
      depthStencil: {
        depthWriteEnabled: true,
        depthCompare: 'less',
        format: this.depthFormat,
      },
    });
  }

  private setupBuffers(): void {
    this.depthTexture = this.device.createTexture({
      size: [this.canvas.width, this.canvas.height],
      format: this.depthFormat,
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });

    const uniformBufferSize = 4 * 16; // 4x4 matrix
    this.uniformBuffer = this.device.createBuffer({
      size: uniformBufferSize,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.uniformBindGroup = this.device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [
        {
          binding: 0,
          resource: {
            buffer: this.uniformBuffer,
          },
        },
      ],
    });

    const aspect = this.canvas.width / this.canvas.height;
    this.projectionMatrix = mat4.perspective((2 * Math.PI) / 5, aspect, 1, 100.0);
    this.modelViewProjectionMatrix = mat4.create();
  }

  private setupText(): void {
    this.textTransforms = [
      this.getTextTransform([0, 0, 1.1]),
      this.getTextTransform([0, 0, -1.1], [0, Math.PI, 0]),
      this.getTextTransform([1.1, 0, 0], [0, Math.PI / 2, 0]),
      this.getTextTransform([-1.1, 0, 0], [0, -Math.PI / 2, 0]),
      this.getTextTransform([0, 1.1, 0], [-Math.PI / 2, 0, 0]),
      this.getTextTransform([0, -1.1, 0], [Math.PI / 2, 0, 0]),
    ];

    this.titleText = this.textRenderer.formatText(this.font, `WebGPU`, {
      centered: true,
      pixelScale: 1 / 128,
    });
    this.largeText = this.textRenderer.formatText(
      this.font,
      `
WebGPU exposes an API for performing operations, such as rendering
and computation, on a Graphics Processing Unit.

Graphics Processing Units, or GPUs for short, have been essential
in enabling rich rendering and computational applications in personal
computing. WebGPU is an API that exposes the capabilities of GPU
hardware for the Web. The API is designed from the ground up to
efficiently map to (post-2014) native GPU APIs. WebGPU is not related
to WebGL and does not explicitly target OpenGL ES.

WebGPU sees physical GPU hardware as GPUAdapters. It provides a
connection to an adapter via GPUDevice, which manages resources, and
the device's GPUQueues, which execute commands. GPUDevice may have
its own memory with high-speed access to the processing units.
GPUBuffer and GPUTexture are the physical resources backed by GPU
memory. GPUCommandBuffer and GPURenderBundle are containers for
user-recorded commands. GPUShaderModule contains shader code. The
other resources, such as GPUSampler or GPUBindGroup, configure the
way physical resources are used by the GPU.

GPUs execute commands encoded in GPUCommandBuffers by feeding data
through a pipeline, which is a mix of fixed-function and programmable
stages. Programmable stages execute shaders, which are special
programs designed to run on GPU hardware. Most of the state of a
pipeline is defined by a GPURenderPipeline or a GPUComputePipeline
object. The state not included in these pipeline objects is set
during encoding with commands, such as beginRenderPass() or
setBlendConstant().`,
      { pixelScale: 1 / 256 }
    );

    this.text = [
      this.textRenderer.formatText(this.font, 'Front', {
        centered: true,
        pixelScale: 1 / 128,
        color: [1, 0, 0, 1],
      }),
      this.textRenderer.formatText(this.font, 'Back', {
        centered: true,
        pixelScale: 1 / 128,
        color: [0, 1, 1, 1],
      }),
      this.textRenderer.formatText(this.font, 'Right', {
        centered: true,
        pixelScale: 1 / 128,
        color: [0, 1, 0, 1],
      }),
      this.textRenderer.formatText(this.font, 'Left', {
        centered: true,
        pixelScale: 1 / 128,
        color: [1, 0, 1, 1],
      }),
      this.textRenderer.formatText(this.font, 'Top', {
        centered: true,
        pixelScale: 1 / 128,
        color: [0, 0, 1, 1],
      }),
      this.textRenderer.formatText(this.font, 'Bottom', {
        centered: true,
        pixelScale: 1 / 128,
        color: [1, 1, 0, 1],
      }),

      this.titleText,
      this.largeText,
    ];
  }

  private setupRenderPass(): void {
    this.renderPassDescriptor = {
      colorAttachments: [
        {
          view: undefined, // Assigned later

          clearValue: [0, 0, 0, 1],
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
      depthStencilAttachment: {
        view: this.depthTexture.createView(),

        depthClearValue: 1.0,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    };
  }

  private getTransformationMatrix(): mat4 {
    const now = Date.now() / 5000;
    const viewMatrix = mat4.identity();
    mat4.translate(viewMatrix, vec3.fromValues(0, 0, -5), viewMatrix);

    const modelMatrix = mat4.identity();
    mat4.translate(modelMatrix, vec3.fromValues(0, 2, -3), modelMatrix);
    mat4.rotate(
      modelMatrix,
      vec3.fromValues(Math.sin(now), Math.cos(now), 0),
      1,
      modelMatrix
    );

    // Update the matrix for the cube
    mat4.multiply(this.projectionMatrix, viewMatrix, this.modelViewProjectionMatrix);
    mat4.multiply(
      this.modelViewProjectionMatrix,
      modelMatrix,
      this.modelViewProjectionMatrix
    );

    // Update the projection and view matrices for the text
    this.textRenderer.updateCamera(this.projectionMatrix, viewMatrix);

    // Update the transform of all the text surrounding the cube
    const textMatrix = mat4.create();
    for (const [index, transform] of this.textTransforms.entries()) {
      mat4.multiply(modelMatrix, transform, textMatrix);
      this.text[index].setTransform(textMatrix);
    }

    // Update the transform of the larger block of text
    const crawl = ((Date.now() - this.startTime) / 2500) % 14;
    mat4.identity(textMatrix);
    mat4.rotateX(textMatrix, -Math.PI / 8, textMatrix);
    mat4.translate(textMatrix, [0, crawl - 3, 0], textMatrix);
    this.titleText.setTransform(textMatrix);
    mat4.translate(textMatrix, [-3, -0.1, 0], textMatrix);
    this.largeText.setTransform(textMatrix);

    return this.modelViewProjectionMatrix;
  }

  private frame = (): void => {
    const transformationMatrix = this.getTransformationMatrix();
    this.device.queue.writeBuffer(
      this.uniformBuffer,
      0,
      transformationMatrix.buffer,
      transformationMatrix.byteOffset,
      transformationMatrix.byteLength
    );
    this.renderPassDescriptor.colorAttachments[0].view = this.context
      .getCurrentTexture()
      .createView();

    const commandEncoder = this.device.createCommandEncoder();
    const passEncoder = commandEncoder.beginRenderPass(this.renderPassDescriptor);
    passEncoder.setPipeline(this.pipeline);
    passEncoder.setBindGroup(0, this.uniformBindGroup);
    passEncoder.setVertexBuffer(0, this.verticesBuffer);
    passEncoder.draw(cubeVertexCount, 1, 0, 0);

    this.textRenderer.render(passEncoder, ...this.text);

    passEncoder.end();
    this.device.queue.submit([commandEncoder.finish()]);

    requestAnimationFrame(this.frame);
  };

  start(): void {
    requestAnimationFrame(this.frame);
  }
}

// Initialize and start the demo
const canvas = document.querySelector('canvas') as HTMLCanvasElement;
const demo = new TextRenderingMsdfDemo(canvas);
await demo.initialize();
demo.start();