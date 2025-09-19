import { mat4, vec3 } from 'wgpu-matrix';

import {
  cubeVertexArray,
  cubeVertexSize,
  cubeUVOffset,
  cubePositionOffset,
  cubeVertexCount,
} from '../../meshes/cube';
import { MsdfText, MsdfTextRenderer } from './msdfText';

import basicVertWGSL from '../../shaders/basic.vert.wgsl';
import vertexPositionColorWGSL from '../../shaders/vertexPositionColor.frag.wgsl';
import { quitIfWebGPUNotAvailable, quitIfLimitLessThan } from '../util';

class TextRenderingMsdfDemo {
  private canvas: HTMLCanvasElement;
  private device: GPUDevice;
  private context: GPUCanvasContext;
  private textRenderer: MsdfTextRenderer;
  private font: any; // Type would be MsdfFont, but it's not exported from msdfText.ts
  private verticesBuffer: GPUBuffer;
  private pipeline: GPURenderPipeline;
  private depthTexture: GPUTexture;
  private uniformBuffer: GPUBuffer;
  private uniformBindGroup: GPUBindGroup;
  private renderPassDescriptor: GPURenderPassDescriptor;
  private projectionMatrix: mat4;
  private modelViewProjectionMatrix: mat4;
  private textTransforms: mat4[];
  private text: MsdfText[];
  private titleText: MsdfText;
  private largeText: MsdfText;
  private startTime: number;
  private presentationFormat: GPUTextureFormat;
  private readonly depthFormat: GPUTextureFormat = 'depth24plus';

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.startTime = Date.now();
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
      powerPreference: 'high-performance',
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
    if (rotation) {
      if (rotation[0] !== 0) mat4.rotateX(textTransform, rotation[0], textTransform);
      if (rotation[1] !== 0) mat4.rotateY(textTransform, rotation[1], textTransform);
      if (rotation[2] !== 0) mat4.rotateZ(textTransform, rotation[2], textTransform);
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
        module: this.device.createShaderModule({ code: basicVertWGSL }),
        buffers: [{
          arrayStride: cubeVertexSize,
          attributes: [
            { shaderLocation: 0, offset: cubePositionOffset, format: 'float32x4' }, // position
            { shaderLocation: 1, offset: cubeUVOffset, format: 'float32x2' }, // uv
          ],
        }],
      },
      fragment: {
        module: this.device.createShaderModule({ code: vertexPositionColorWGSL }),
        targets: [{ format: this.presentationFormat }],
      },
      primitive: {
        cullMode: 'back',
      },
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
      entries: [{
        binding: 0,
        resource: { buffer: this.uniformBuffer },
      }],
    });

    const aspect = this.canvas.width / this.canvas.height;
    this.projectionMatrix = mat4.perspective((2 * Math.PI) / 5, aspect, 1, 100.0);
    this.modelViewProjectionMatrix = mat4.create();
  }

  private setupText(): void {
    this.textTransforms = this._createTextSideTransforms();
    this._createTextObjects();
  }

  private _createTextSideTransforms(): mat4[] {
    return [
      this.getTextTransform([0, 0, 1.1]), // Front
      this.getTextTransform([0, 0, -1.1], [0, Math.PI, 0]), // Back
      this.getTextTransform([1.1, 0, 0], [0, Math.PI / 2, 0]), // Right
      this.getTextTransform([-1.1, 0, 0], [0, -Math.PI / 2, 0]), // Left
      this.getTextTransform([0, 1.1, 0], [-Math.PI / 2, 0, 0]), // Top
      this.getTextTransform([0, -1.1, 0], [Math.PI / 2, 0, 0]), // Bottom
    ];
  }

  private _createTextObjects(): void {
    const sideTextDefs = [
      { content: 'Front', color: [1, 0, 0, 1] as [number,number,number,number] },
      { content: 'Back', color: [0, 1, 1, 1] as [number,number,number,number] },
      { content: 'Right', color: [0, 1, 0, 1] as [number,number,number,number] },
      { content: 'Left', color: [1, 0, 1, 1] as [number,number,number,number] },
      { content: 'Top', color: [0, 0, 1, 1] as [number,number,number,number] },
      { content: 'Bottom', color: [1, 1, 0, 1] as [number,number,number,number] },
    ];

    const sideTexts = sideTextDefs.map(def =>
      this.textRenderer.formatText(this.font, def.content, {
        centered: true,
        pixelScale: 1 / 128,
        color: def.color,
      })
    );

    this.titleText = this.textRenderer.formatText(this.font, `WebGPU`, {
      centered: true,
      pixelScale: 1 / 128,
    });

    const largeTextContent = `
WebGPU exposes an API for performing operations, such as rendering
and computation, on a Graphics Processing Unit.

Graphics Processing Units, or GPUs for short, have been essential
in enabling rich rendering and computational applications in personal
computing. WebGPU is an API that exposes the capabilities of GPU
hardware for the Web. The API is designed from the ground up to
efficiently map to (post-2014) native GPU APIs. WebGPU is not related
to WebGL and does not explicitly target OpenGL ES.`;

    this.largeText = this.textRenderer.formatText(this.font, largeTextContent, {
      pixelScale: 1 / 256
    });

    this.text = [...sideTexts, this.titleText, this.largeText];
  }

  private setupRenderPass(): void {
    this.renderPassDescriptor = {
      colorAttachments: [{
        view: undefined, // Assigned later
        clearValue: [0, 0, 0, 1],
        loadOp: 'clear',
        storeOp: 'store',
      }],
      depthStencilAttachment: {
        view: this.depthTexture.createView(),
        depthClearValue: 1.0,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    };
  }

  private _updateMatrices(): void {
    const now = Date.now() / 5000;

    const viewMatrix = mat4.identity();
    mat4.translate(viewMatrix, vec3.fromValues(0, 0, -5), viewMatrix);

    const modelMatrix = mat4.identity();
    mat4.translate(modelMatrix, vec3.fromValues(0, 2, -3), modelMatrix);
    mat4.rotate(modelMatrix, vec3.fromValues(Math.sin(now), Math.cos(now), 0), 1, modelMatrix);

    // Update cube's MVP matrix and write to buffer
    mat4.multiply(this.projectionMatrix, viewMatrix, this.modelViewProjectionMatrix);
    mat4.multiply(this.modelViewProjectionMatrix, modelMatrix, this.modelViewProjectionMatrix);
    this.device.queue.writeBuffer(this.uniformBuffer, 0, this.modelViewProjectionMatrix as ArrayBuffer);

    // Update text renderer's camera
    this.textRenderer.updateCamera(this.projectionMatrix, viewMatrix);

    // Update transforms for all text objects
    this._updateTextTransforms(modelMatrix);
  }

  private _updateTextTransforms(modelMatrix: mat4): void {
    // Update transforms for text on cube faces
    const textMatrix = mat4.create();
    for (const [index, transform] of this.textTransforms.entries()) {
      mat4.multiply(modelMatrix, transform, textMatrix);
      // The side texts are the first elements in the this.text array
      this.text[index].setTransform(textMatrix);
    }

    // Update transforms for scrolling text
    const crawl = ((Date.now() - this.startTime) / 2500) % 14;
    mat4.identity(textMatrix);
    mat4.rotateX(textMatrix, -Math.PI / 8, textMatrix);
    mat4.translate(textMatrix, [0, crawl - 3, 0], textMatrix);
    this.titleText.setTransform(textMatrix);
    mat4.translate(textMatrix, [-3, -0.1, 0], textMatrix);
    this.largeText.setTransform(textMatrix);
  }

  private frame = (): void => {
    this._updateMatrices();

    this.renderPassDescriptor.colorAttachments[0].view = this.context
      .getCurrentTexture()
      .createView();

    const commandEncoder = this.device.createCommandEncoder();
    const passEncoder = commandEncoder.beginRenderPass(this.renderPassDescriptor);

    passEncoder.setPipeline(this.pipeline);
    passEncoder.setBindGroup(0, this.uniformBindGroup);
    passEncoder.setVertexBuffer(0, this.verticesBuffer);
    passEncoder.draw(cubeVertexCount);

    this.textRenderer.render(passEncoder, ...this.text);

    passEncoder.end();
    this.device.queue.submit([commandEncoder.finish()]);

    requestAnimationFrame(this.frame);
  };

  start(): void {
    requestAnimationFrame(this.frame);
  }
}

async function main() {
  const canvas = document.querySelector('canvas');
  if (!canvas) {
    console.error('Canvas element not found');
    return;
  }
  const demo = new TextRenderingMsdfDemo(canvas);
  await demo.initialize();
  demo.start();
}

main().catch(err => console.error(err));
