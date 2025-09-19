import { mat4, Mat4 } from 'wgpu-matrix';

// Import the WebGPU Shading Language (WGSL) code for rendering MSDF text.
import msdfTextWGSL from './msdfText.wgsl';
// Import type definitions for MSDF font data structures.
import { MsdfChar, MsdfFont } from './msdfFont';

/**
 * Interface defining the measurement properties of a block of formatted text.
 */
export interface MsdfTextMeasurements {
  width: number; // The maximum width of the text block in pixels.
  height: number; // The total height of the text block in pixels.
  lineWidths: number[]; // An array containing the width of each individual line.
  printedCharCount: number; // The number of visible characters to be rendered.
}

/**
 * Represents a specific instance of text to be rendered.
 * It holds the text's transform, color, and other properties in a GPU buffer.
 */
export class MsdfText {
  // A constant defining the size of the buffer array for text properties (transform, color, etc.).
  // Mat4 (4x4 matrix) = 16 floats. Color (RGBA) = 4 floats. PixelScale = 1 float. Padding = 3 floats. Total = 24.
  public static readonly ARRAY_BUFFER_LENGTH: number = 24;
  // A CPU-side Float32Array to stage data before writing to the GPU buffer.
  private bufferArray = new Float32Array(MsdfText.ARRAY_BUFFER_LENGTH);
  // A dirty flag to avoid unnecessary GPU buffer writes.
  private bufferArrayDirty = true;

  constructor(
    public device: GPUDevice,
    private renderBundle: GPURenderBundle,
    public measurements: MsdfTextMeasurements,
    public font: MsdfFont,
    public textBuffer: GPUBuffer,
    private options: MsdfTextFormattingOptions
  ) {
    // Initialize the transform matrix to an identity matrix.
    mat4.identity(this.bufferArray);
    // Set a default color (white).
    this.setColor(1, 1, 1, 1);
    // Set a default pixel scale, important for the MSDF shader.
    this.setPixelScale(1 / 512);
    this.bufferArrayDirty = true;

    // Apply options if provided.
    if (options.pixelScale !== undefined) {
      this.setPixelScale(options.pixelScale);
    }
    if (options.color !== undefined) {
      this.setColor(...options.color);
    }
  }

  /**
   * Gets the pre-recorded render bundle for this text object.
   * If the text properties (transform, color) have changed, it updates the GPU buffer first.
   * @returns {GPURenderBundle} The render bundle for drawing this text.
   */
  getRenderBundle(): GPURenderBundle {
    if (this.bufferArrayDirty) {
      this.bufferArrayDirty = false;
      // Write the updated data from the CPU-side array to the GPU buffer.
      this.device.queue.writeBuffer(
        this.textBuffer,
        0,
        this.bufferArray,
        0,
        this.bufferArray.length
      );
    }
    return this.renderBundle;
  }

  /**
   * Sets the transformation matrix for this text instance.
   * @param {Mat4} matrix - The 4x4 transformation matrix.
   */
  setTransform(matrix: Mat4) {
    mat4.copy(matrix, this.bufferArray);
    this.bufferArrayDirty = true;
  }

  /**
   * Sets the color of the text.
   * @param {number} r - Red component (0-1).
   * @param {number} g - Green component (0-1).
   * @param {number} b - Blue component (0-1).
   * @param {number} a - Alpha component (0-1), defaults to 1.0.
   */
  setColor(r: number, g: number, b: number, a: number = 1.0) {
    // Color data is stored after the 16-float matrix in the buffer array.
    this.bufferArray[16] = r;
    this.bufferArray[17] = g;
    this.bufferArray[18] = b;
    this.bufferArray[19] = a;
    this.bufferArrayDirty = true;
  }

  /**
   * Sets the pixel scale, which is used by the MSDF shader to maintain sharpness.
   * @param {number} pixelScale - The scale factor.
   */
  setPixelScale(pixelScale: number) {
    // Pixel scale is stored after the color data.
    this.bufferArray[20] = pixelScale;
    this.bufferArrayDirty = true;
  }
}

/**
 * Interface for options used when formatting text.
 */
export interface MsdfTextFormattingOptions {
  centered?: boolean; // If true, the text will be centered horizontally and vertically.
  pixelScale?: number; // Overrides the default pixel scale.
  color?: [number, number, number, number]; // Sets the text color [r, g, b, a].
}

/**
 * Internal state for the text measurement process.
 */
interface TextMeasurementState {
  maxWidth: number;
  textOffsetX: number;
  textOffsetY: number;
  line: number;
  printedCharCount: number;
  lineWidths: number[];
}

/**
 * The main renderer class responsible for loading fonts, formatting text,
 * and managing the WebGPU pipeline for MSDF text rendering.
 */
export class MsdfTextRenderer {
  fontBindGroupLayout: GPUBindGroupLayout;
  textBindGroupLayout: GPUBindGroupLayout;
  pipelinePromise: Promise<GPURenderPipeline>;
  sampler: GPUSampler;
  cameraUniformBuffer: GPUBuffer;

  renderBundleDescriptor: GPURenderBundleEncoderDescriptor;
  // A CPU-side array to hold camera projection and view matrices.
  cameraArray: Float32Array = new Float32Array(16 * 2);

  constructor(
    public device: GPUDevice,
    colorFormat: GPUTextureFormat,
    depthFormat: GPUTextureFormat
  ) {
    this.renderBundleDescriptor = {
      colorFormats: [colorFormat],
      depthStencilFormat: depthFormat,
    };

    this.sampler = this._createSampler();
    this.cameraUniformBuffer = this._createCameraUniformBuffer();

    const layouts = this._createBindGroupLayouts();
    this.fontBindGroupLayout = layouts.font;
    this.textBindGroupLayout = layouts.text;

    this.pipelinePromise = this._createRenderPipeline(colorFormat, depthFormat);
  }

  /**
   * Creates a sampler for the font texture atlas.
   * @private
   */
  private _createSampler(): GPUSampler {
    return this.device.createSampler({
      label: 'MSDF text sampler',
      minFilter: 'linear',
      magFilter: 'linear',
      mipmapFilter: 'linear',
      maxAnisotropy: 16,
    });
  }

  /**
   * Creates a uniform buffer for camera matrices.
   * @private
   */
  private _createCameraUniformBuffer(): GPUBuffer {
    return this.device.createBuffer({
      label: 'MSDF camera uniform buffer',
      size: this.cameraArray.byteLength,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.UNIFORM,
    });
  }

  /**
   * Creates the bind group layouts for the font and text data.
   * @private
   */
  private _createBindGroupLayouts() {
    const fontBindGroupLayout = this.device.createBindGroupLayout({
      label: 'MSDF font group layout',
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: {} }, // Font texture atlas
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: {} }, // Texture sampler
        { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } }, // Character data
      ],
    });

    const textBindGroupLayout = this.device.createBindGroupLayout({
      label: 'MSDF text group layout',
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: {} }, // Camera uniforms
        { binding: 1, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } }, // Text instance data
      ],
    });
    return { font: fontBindGroupLayout, text: textBindGroupLayout };
  }

  /**
   * Creates the WebGPU render pipeline for rendering the text.
   * @private
   */
  private _createRenderPipeline(
    colorFormat: GPUTextureFormat,
    depthFormat: GPUTextureFormat
  ): Promise<GPURenderPipeline> {
    const shaderModule = this.device.createShaderModule({
      label: 'MSDF text shader',
      code: msdfTextWGSL,
    });

    return this.device.createRenderPipelineAsync({
      label: `msdf text pipeline`,
      layout: this.device.createPipelineLayout({
        bindGroupLayouts: [this.fontBindGroupLayout, this.textBindGroupLayout],
      }),
      vertex: {
        module: shaderModule,
        entryPoint: 'vertexMain',
      },
      fragment: {
        module: shaderModule,
        entryPoint: 'fragmentMain',
        targets: [
          {
            format: colorFormat,
            // Enable alpha blending for transparency.
            blend: {
              color: {
                srcFactor: 'src-alpha',
                dstFactor: 'one-minus-src-alpha',
              },
              alpha: {
                srcFactor: 'one',
                dstFactor: 'one',
              },
            },
          },
        ],
      },
      primitive: {
        topology: 'triangle-strip', // Each character is rendered as a quad (2 triangles).
        stripIndexFormat: 'uint32',
      },
      depthStencil: {
        depthWriteEnabled: false, // Text is often rendered last, so depth write can be off.
        depthCompare: 'less',
        format: depthFormat,
      },
    });
  }

  /**
   * Helper function to load an image from a URL and create a GPUTexture.
   * @param {string} url - The URL of the image to load.
   * @returns {Promise<GPUTexture>} A promise that resolves to the created GPUTexture.
   */
  async loadTexture(url: string): Promise<GPUTexture> {
    const response = await fetch(url);
    const imageBitmap = await createImageBitmap(await response.blob());

    const texture = this.device.createTexture({
      label: `MSDF font texture ${url}`,
      size: [imageBitmap.width, imageBitmap.height, 1],
      format: 'rgba8unorm',
      usage:
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_DST |
        GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.device.queue.copyExternalImageToTexture(
      { source: imageBitmap },
      { texture },
      [imageBitmap.width, imageBitmap.height]
    );
    return texture;
  }

  /**
   * Loads font data from a JSON file and its associated texture pages.
   * @param {string} fontJsonUrl - URL to the font's JSON definition file.
   * @returns {Promise<MsdfFont>} A promise that resolves to an MsdfFont object.
   */
  async createFont(fontJsonUrl: string): Promise<MsdfFont> {
    const response = await fetch(fontJsonUrl);
    const json = await response.json();

    const i = fontJsonUrl.lastIndexOf('/');
    const baseUrl = i !== -1 ? fontJsonUrl.substring(0, i + 1) : '';

    // Load all texture pages defined in the JSON file.
    const pagePromises = json.pages.map(pageUrl => this.loadTexture(baseUrl + pageUrl));

    // Create a storage buffer for all character layout data.
    const charCount = json.chars.length;
    const charsBuffer = this.device.createBuffer({
      label: 'MSDF character layout buffer',
      size: charCount * Float32Array.BYTES_PER_ELEMENT * 8, // Each char has 8 float values.
      usage: GPUBufferUsage.STORAGE,
      mappedAtCreation: true,
    });

    const charsArray = new Float32Array(charsBuffer.getMappedRange());
    const u = 1 / json.common.scaleW; // UV normalization factors.
    const v = 1 / json.common.scaleH;
    const chars: { [x: number]: MsdfChar } = {};

    // Populate the buffer with data for each character.
    let offset = 0;
    for (const [i, char] of json.chars.entries()) {
      chars[char.id] = char;
      chars[char.id].charIndex = i;
      // [texOffset.x, texOffset.y, texExtent.x, texExtent.y, size.x, size.y, offset.x, offset.y]
      charsArray.set([
        char.x * u,
        char.y * v,
        char.width * u,
        char.height * v,
        char.width,
        char.height,
        char.xoffset,
        -char.yoffset // Y is often flipped in texture coordinates.
      ], offset);
      offset += 8;
    }

    charsBuffer.unmap();

    const pageTextures = await Promise.all(pagePromises);

    // Create the bind group for this font.
    const bindGroup = this.device.createBindGroup({
      label: 'msdf font bind group',
      layout: this.fontBindGroupLayout,
      entries: [
        { binding: 0, resource: pageTextures[0].createView() }, // TODO: Allow multi-page fonts
        { binding: 1, resource: this.sampler },
        { binding: 2, resource: { buffer: charsBuffer } },
      ],
    });

    // Parse kerning data for character pair adjustments.
    const kernings = new Map<number, Map<number, number>>();
    if (json.kernings) {
      for (const kerning of json.kernings) {
        let charKerning = kernings.get(kerning.first);
        if (!charKerning) {
          charKerning = new Map<number, number>();
          kernings.set(kerning.first, charKerning);
        }
        charKerning.set(kerning.second, kerning.amount);
      }
    }

    return new MsdfFont(
      await this.pipelinePromise,
      bindGroup,
      json.common.lineHeight,
      chars,
      kernings
    );
  }

  /**
   * Takes a string of text and formats it for rendering, creating an MsdfText object.
   * @param {MsdfFont} font - The font to use.
   * @param {string} text - The text string to format.
   * @param {MsdfTextFormattingOptions} options - Formatting options.
   * @returns {MsdfText} An object representing the formatted, renderable text.
   */
  formatText(
    font: MsdfFont,
    text: string,
    options: MsdfTextFormattingOptions = {}
  ): MsdfText {
    const textBuffer = this.device.createBuffer({
      label: 'msdf text buffer',
      size: (MsdfText.ARRAY_BUFFER_LENGTH + text.length * 4) * Float32Array.BYTES_PER_ELEMENT,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      mappedAtCreation: true,
    });

    const textArray = new Float32Array(textBuffer.getMappedRange());

    // Calculate character positions and get measurements.
    const measurements = this.measureTextForFormatting(options, font, text, textArray);

    textBuffer.unmap();
    // Pre-record the drawing commands for this text into a render bundle.
    const renderBundle = this.generateRenderBundle(textBuffer, font, measurements);

    return new MsdfText(
      this.device,
      renderBundle,
      measurements,
      font,
      textBuffer,
      options
    );
  }

  /**
   * Private helper to measure text and fill the text array buffer based on formatting options.
   */
  private measureTextForFormatting(options: MsdfTextFormattingOptions, font: MsdfFont, text: string, textArray: Float32Array) {
    let offset = MsdfText.ARRAY_BUFFER_LENGTH; // Start writing after the header (transform, color, etc.)
    if (options.centered) {
      // First pass: measure the text to get total width/height for centering.
      const measurements = this.measureText(font, text);

      // Second pass: measure again, but this time write the centered positions to the buffer.
      return this.measureText(
        font,
        text,
        (textX: number, textY: number, line: number, char: MsdfChar) => {
          // Calculate horizontal offset to center the current line.
          const lineOffset = measurements.width * -0.5 + (measurements.lineWidths[line] * 0.5);

          textArray[offset] = textX - lineOffset;
          textArray[offset + 1] = textY + measurements.height * 0.5; // Center vertically
          textArray[offset + 2] = char.charIndex;
          offset += 4; // Each char entry is 4 floats (x, y, charIndex, padding).
        }
      );
    } else {
      // If not centered, just do a single pass to measure and write positions.
      return this.measureText(
        font,
        text,
        (textX: number, textY: number, line: number, char: MsdfChar) => {
          textArray[offset] = textX;
          textArray[offset + 1] = textY;
          textArray[offset + 2] = char.charIndex;
          offset += 4;
        }
      );
    }
  }

  /**
   * Private helper to generate a GPURenderBundle for a given text buffer.
   */
  private generateRenderBundle(textBuffer: GPUBuffer, font: MsdfFont, measurements: MsdfTextMeasurements): GPURenderBundle {
    // Create the bind group specific to this text instance.
    const bindGroup = this.device.createBindGroup({
      label: 'msdf text bind group',
      layout: this.textBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: this.cameraUniformBuffer } },
        { binding: 1, resource: { buffer: textBuffer } },
      ],
    });

    const encoder = this.device.createRenderBundleEncoder(
      this.renderBundleDescriptor
    );
    encoder.setPipeline(font.pipeline);
    encoder.setBindGroup(0, font.bindGroup); // Font data
    encoder.setBindGroup(1, bindGroup);   // Instance data
    // Draw 4 vertices (to form a quad) for each character instance.
    encoder.draw(4, measurements.printedCharCount);
    return encoder.finish();
  }

  /**
   * Processes a single character to update the measurement state.
   * @private
   */
  private _processCharForMeasurement(
    charCode: number,
    nextCharCode: number,
    font: MsdfFont,
    state: TextMeasurementState,
    charCallback?: (x: number, y: number, line: number, char: MsdfChar) => void
  ) {
    switch (charCode) {
      case 10: // Newline ('\n')
        state.lineWidths.push(state.textOffsetX);
        state.line++;
        state.maxWidth = Math.max(state.maxWidth, state.textOffsetX);
        state.textOffsetX = 0;
        state.textOffsetY -= font.lineHeight;
      // Falls through to handle CR/LF sequences correctly.
      case 13: // Carriage Return ('\r')
        break;
      case 32: // Space
        // For spaces, just advance the offset without adding a drawable character.
        state.textOffsetX += font.getXAdvance(charCode);
        break;
      default: {
        if (charCallback) {
          charCallback(
            state.textOffsetX,
            state.textOffsetY,
            state.line,
            font.getChar(charCode)
          );
        }
        state.textOffsetX += font.getXAdvance(charCode, nextCharCode);
        state.printedCharCount++;
      }
    }
  }

  /**
   * Iterates through a string to calculate its dimensions based on the font's metrics.
   * Can optionally execute a callback for each printable character.
   * @param {MsdfFont} font - The font to use for metrics.
   * @param {string} text - The text to measure.
   * @param {function} [charCallback] - A callback to execute for each character.
   * @returns {MsdfTextMeasurements} The calculated dimensions of the text.
   */
  measureText(
    font: MsdfFont,
    text: string,
    charCallback?: (x: number, y: number, line: number, char: MsdfChar) => void
  ): MsdfTextMeasurements {
    const state: TextMeasurementState = {
      maxWidth: 0,
      lineWidths: [],
      textOffsetX: 0,
      textOffsetY: 0,
      line: 0,
      printedCharCount: 0,
    };

    let nextCharCode = text.charCodeAt(0);
    for (let i = 0; i < text.length; ++i) {
      const charCode = nextCharCode;
      nextCharCode = i < text.length - 1 ? text.charCodeAt(i + 1) : -1;
      this._processCharForMeasurement(charCode, nextCharCode, font, state, charCallback);
    }

    state.lineWidths.push(state.textOffsetX);
    state.maxWidth = Math.max(state.maxWidth, state.textOffsetX);

    return {
      width: state.maxWidth,
      height: state.lineWidths.length * font.lineHeight,
      lineWidths: state.lineWidths,
      printedCharCount: state.printedCharCount
    };
  }

  /**
   * Updates the camera uniform buffer with new projection and view matrices.
   * @param {Mat4} projection - The projection matrix.
   * @param {Mat4} view - The view matrix.
   */
  updateCamera(projection: Mat4, view: Mat4) {
    this.cameraArray.set(projection, 0);
    this.cameraArray.set(view, 16);
    this.device.queue.writeBuffer(
      this.cameraUniformBuffer,
      0,
      this.cameraArray
    );
  }

  /**
   * Executes the render bundles for one or more MsdfText objects in a given render pass.
   * @param {GPURenderPassEncoder} renderPass - The current render pass encoder.
   * @param {MsdfText[]} text - The text objects to render.
   */
  render(renderPass: GPURenderPassEncoder, ...text: MsdfText[]) {
    const renderBundles = text.map((t) => t.getRenderBundle());
    renderPass.executeBundles(renderBundles);
  }
}
