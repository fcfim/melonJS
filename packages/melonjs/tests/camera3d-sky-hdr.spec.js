import { describe, expect, it, vi } from "vitest";
import {
	Camera3d,
	Light3d,
	loader,
	ShaderEffect,
	video,
} from "../src/index.js";
import { parseHDR } from "../src/loader/parsers/compressed_textures/parseHDR.js";
import { GPU_BACKENDS, useGPUBackend } from "./helpers/backends.js";
import { drawFrame, litQuad, rgbAt } from "./helpers/lit-quad.js";

/**
 * A Radiance HDR panorama as the sky of a `Camera3d`, on both GPU backends:
 * its colours as the display shows them, as a normal panorama where nothing
 * brighter than white is kept, and what is above white kept for the
 * reflections and for the effects of an `hdr` renderer.
 *
 * WebGPU needs an adapter: a headless browser has none, and those skip
 * (`webgpu_sky.spec.js` and `webgpu_compressed.spec.js` pin what WebGPU is
 * handed there).
 */

/**
 * A 64 × 32 Radiance file, its rows flat: `top` (linear light, each channel
 * a mantissa of 256ths times a power of two) over `bottom`.
 */
function radiance(top, bottom = top) {
	const header = new TextEncoder().encode(
		"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 32 +X 64\n",
	);
	const bytes = new Uint8Array(header.length + 64 * 32 * 4);
	bytes.set(header);
	const rgbe = (linear) => {
		const exponent = Math.ceil(Math.log2(Math.max(...linear, 1e-6)) + 1e-9);
		return [
			...linear.map((c) => {
				return Math.min(255, Math.round(c * 2 ** (8 - exponent)));
			}),
			exponent + 128,
		];
	};
	const rows = [rgbe(top), rgbe(bottom)];
	for (let i = 0, o = header.length; i < 64 * 32; i++, o += 4) {
		bytes.set(rows[i < 64 * 16 ? 0 : 1], o);
	}
	return parseHDR(bytes.buffer);
}

const SIZE = 128;
const MIDDLE = SIZE / 2;

const near = (rgb, target, tolerance = 8) => {
	return rgb.every((c, i) => {
		return Math.abs(c - target[i]) <= tolerance;
	});
};

const camera = () => {
	const cam = new Camera3d(0, 0, SIZE, SIZE);
	cam.setPosition(0, 0, 0);
	cam.update(0);
	return cam;
};

const pixel = async (renderer, cam, meshes) => {
	const lights = [new Light3d({ type: "ambient", intensity: 1 })];
	return rgbAt(await drawFrame(renderer, cam, meshes, lights), MIDDLE, MIDDLE);
};

for (const [name, backend] of GPU_BACKENDS) {
	describe(`Camera3d HDR sky on ${name}`, () => {
		const getRenderer = useGPUBackend(backend, SIZE, {
			failIfMajorPerformanceCaveat: false,
		});

		it("draws what is below white in the display's colours", async (ctx) => {
			const r = getRenderer(ctx);
			const cam = camera().setSky({ panorama: radiance([0.5, 0.25, 0.125]) });
			// each channel through the sRGB curve
			expect(near(await pixel(r, cam, []), [188, 137, 99])).toBe(true);
		});

		it("looks as a normal panorama of the same colours does", async (ctx) => {
			const r = getRenderer(ctx);
			const canvas = document.createElement("canvas");
			canvas.width = 64;
			canvas.height = 32;
			const context = canvas.getContext("2d");
			context.fillStyle = "rgb(188, 137, 99)";
			context.fillRect(0, 0, 64, 32);
			const rough = litQuad({ metallic: 1, roughness: 0.6 });
			const normal = camera().setSky({ panorama: canvas });
			const hdr = camera().setSky({ panorama: radiance([0.5, 0.25, 0.125]) });
			for (const meshes of [[], [rough]]) {
				const expected = await pixel(r, normal, meshes);
				expect(near(await pixel(r, hdr, meshes), expected, 3)).toBe(true);
			}
		});

		it("stops at white what is above it, as any other colour", async (ctx) => {
			const r = getRenderer(ctx);
			const cam = camera().setSky({ panorama: radiance([16, 8, 0]) });
			expect(near(await pixel(r, cam, []), [255, 255, 0])).toBe(true);
		});

		it("scales with intensity", async (ctx) => {
			const r = getRenderer(ctx);
			const cam = camera().setSky({
				panorama: radiance([0.5, 0.25, 0.125]),
				intensity: 0.5,
			});
			expect(near(await pixel(r, cam, []), [94, 68, 50])).toBe(true);
		});

		it("reflects what is above white as it is", async (ctx) => {
			const r = getRenderer(ctx);
			const cam = camera().setSky({ panorama: radiance([16, 8, 0]) });
			const mirror = litQuad({ metallic: 1, roughness: 0 });
			expect(near(await pixel(r, cam, [mirror]), [255, 255, 0])).toBe(true);
		});

		it("a rough surface reads the levels the image came with, averaged as light", async (ctx) => {
			const r = getRenderer(ctx);
			// half the sky at 0.5, half black: 0.25 of light all round, which
			// the display shows as 137 (the mean of the two display colours
			// would be 94)
			const cam = camera().setSky({
				panorama: radiance([0.5, 0.5, 0.5], [0, 0, 0]),
			});
			const rough = litQuad({ metallic: 1, roughness: 1 });
			expect(near(await pixel(r, cam, [rough]), [137, 137, 137], 14)).toBe(
				true,
			);
		});
	});

	describe(`Camera3d HDR sky on ${name}, with hdr`, () => {
		const getRenderer = useGPUBackend(backend, SIZE, {
			failIfMajorPerformanceCaveat: false,
			hdr: true,
		});

		it("stops at white still for a camera with no effect, drawn in 8 bits", async (ctx) => {
			const r = getRenderer(ctx);
			if (!r.supportsHDR) {
				ctx.skip("no half-float render targets here");
			}
			const cam = camera().setSky({ panorama: radiance([16, 8, 0]) });
			expect(near(await pixel(r, cam, []), [255, 255, 0])).toBe(true);
		});

		it("reaches the camera's effects above white, in its own colour", async (ctx) => {
			const r = getRenderer(ctx);
			if (!r.supportsHDR) {
				ctx.skip("no half-float render targets here");
			}
			const cam = camera().setSky({ panorama: radiance([16, 8, 0]) });
			// a quarter of what the effect is given: (3.29, 2.45, 0) of the
			// display's white, which cut off at white first would come out
			// (64, 64, 0)
			cam.addPostEffect(
				new ShaderEffect(r, {
					glsl: "vec4 apply(vec4 color, vec2 uv) { return vec4(color.rgb * 0.25, color.a); }",
					wgsl: "fn apply(color : vec4f, uv : vec2f) -> vec4f { return vec4f(color.rgb * 0.25, color.a); }",
				}),
			);
			expect(near(await pixel(r, cam, []), [210, 156, 0])).toBe(true);
			// and so does its reflection in a mirror
			const mirror = litQuad({ metallic: 1, roughness: 0 });
			expect(near(await pixel(r, cam, [mirror]), [210, 156, 0])).toBe(true);
		});
	});
}

describe("Camera3d HDR sky on WebGL 2: the texture", () => {
	const getRenderer = useGPUBackend(video.WEBGL, SIZE, {
		failIfMajorPerformanceCaveat: false,
	});

	it("uploads its own levels as RGB9_E5, and generates none", async (ctx) => {
		const r = getRenderer(ctx);
		const gl = r.gl;
		const generate = vi.spyOn(gl, "generateMipmap");
		const storage = vi.spyOn(gl, "texStorage2D");
		try {
			gl.getError(); // start from a clean error flag
			const cam = camera().setSky({ panorama: radiance([0.5, 0.25, 0.125]) });
			await pixel(r, cam, []);
			expect(gl.getError()).toBe(gl.NO_ERROR);
			// 64 × 32 down to 1 × 1
			expect(storage).toHaveBeenCalledWith(
				gl.TEXTURE_2D,
				7,
				gl.RGB9_E5,
				64,
				32,
			);
			expect(generate).not.toHaveBeenCalled();
		} finally {
			generate.mockRestore();
			storage.mockRestore();
		}
	});

	it("loads from a .hdr file, and is freed when that is unloaded", async (ctx) => {
		const r = getRenderer(ctx);
		const gl = r.gl;
		await new Promise((resolve, reject) => {
			loader.load(
				{ name: "orange", type: "image", src: "/data/img/orange.hdr" },
				resolve,
				reject,
			);
		});
		const cam = camera().setSky({ panorama: "orange" });
		expect(near(await pixel(r, cam, []), [255, 255, 0])).toBe(true);
		const deleted = vi.spyOn(gl, "deleteTexture");
		try {
			loader.unload({ name: "orange", type: "image" });
			expect(deleted).toHaveBeenCalledTimes(1);
		} finally {
			deleted.mockRestore();
		}
	});

	// last: it takes this application's context away and brings it back
	it("is uploaded again after the context is lost and restored", async (ctx) => {
		const r = getRenderer(ctx);
		const cam = camera().setSky({ panorama: radiance([0.5, 0.25, 0.125]) });
		expect(near(await pixel(r, cam, []), [188, 137, 99])).toBe(true);
		const context = r.gl.getExtension("WEBGL_lose_context");
		context.loseContext();
		await vi.waitUntil(() => {
			return r.isContextValid === false;
		});
		// a context cannot be restored from the event of its loss
		await new Promise((resolve) => {
			setTimeout(resolve, 20);
		});
		context.restoreContext();
		await vi.waitUntil(() => {
			return r.isContextValid;
		});
		expect(near(await pixel(r, cam, []), [188, 137, 99])).toBe(true);
	});
});
