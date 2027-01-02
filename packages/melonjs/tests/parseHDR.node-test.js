/**
 * Radiance HDR parser unit tests.
 *
 * Tests the parseHDR function directly with synthetic `.hdr` files.
 * Run with: node --test tests/parseHDR.node-test.js
 */
import assert from "node:assert";
import { describe, it } from "node:test";
import { parseHDR } from "../src/loader/parsers/compressed_textures/parseHDR.js";

const RGB9_E5 = 0x8c3d;

// RGBE pixels, and the linear light each stands for
const WHITE = [128, 128, 128, 129]; // 1, 1, 1
const SUN = [128, 64, 0, 133]; // 16, 8, 0
const GREY = [128, 128, 128, 127]; // 0.25
const BLACK = [0, 0, 0, 0];

/** linear light as the parser stores it */
function display(linear) {
	return linear <= 0.0031308
		? linear * 12.92
		: 1.055 * linear ** (1 / 2.4) - 0.055;
}

/** rows as they are, four bytes a pixel */
function flat(rows) {
	return rows.flat(2);
}

/** rows in the new run-length coding: each channel as literals of up to 128 */
function newRLE(rows) {
	const out = [];
	for (const row of rows) {
		out.push(2, 2, row.length >> 8, row.length & 0xff);
		for (let c = 0; c < 4; c++) {
			for (let x = 0; x < row.length; x += 128) {
				const chunk = row.slice(x, x + 128);
				out.push(
					chunk.length,
					...chunk.map((p) => {
						return p[c];
					}),
				);
			}
		}
	}
	return out;
}

/**
 * Build a `.hdr` file in memory.
 * @param {number} width - the size written in the header
 * @param {number} height - the size written in the header
 * @param {number[]} pixels - the bytes after the header
 * @param {object} [header] - the header's lines, to write a wrong one
 */
function buildHDR(width, height, pixels, header = {}) {
	const text =
		`${header.signature ?? "#?RADIANCE"}\n` +
		"# made by a test\n" +
		`FORMAT=${header.format ?? "32-bit_rle_rgbe"}\n` +
		"EXPOSURE=1.0\n" +
		"\n" +
		`${header.size ?? `-Y ${height} +X ${width}`}\n`;
	const bytes = new Uint8Array(text.length + pixels.length);
	for (let i = 0; i < text.length; i++) {
		bytes[i] = text.charCodeAt(i);
	}
	bytes.set(pixels, text.length);
	return bytes.buffer;
}

/** the three colours of a pixel of a level (an RGB9_E5 texel), as numbers */
function pixelAt(level, x, y) {
	const texel = level.data[y * level.width + x];
	const scale = 2 ** ((texel >>> 27) - 24);
	return [
		(texel & 0x1ff) * scale,
		((texel >>> 9) & 0x1ff) * scale,
		((texel >>> 18) & 0x1ff) * scale,
	];
}

/** equal as far as nine bits under the largest of the three go */
function assertNear(actual, expected) {
	const step = Math.max(...expected) / 500 + 1e-6;
	for (let i = 0; i < expected.length; i++) {
		assert.ok(
			Math.abs(actual[i] - expected[i]) <= step,
			`${actual} is not ${expected}`,
		);
	}
}

describe("parseHDR", () => {
	it("should read a flat file as an RGB9_E5 texture", () => {
		const result = parseHDR(
			buildHDR(
				2,
				2,
				flat([
					[WHITE, SUN],
					[GREY, BLACK],
				]),
			),
		);

		assert.strictEqual(result.width, 2);
		assert.strictEqual(result.height, 2);
		assert.strictEqual(result.format, RGB9_E5);
		assert.strictEqual(result.compressed, true);
		assert.strictEqual(result.generateMipmap, false);
		assert.ok(result.mipmaps[0].data instanceof Uint32Array);
		assert.strictEqual(result.mipmaps[0].data.length, 2 * 2);
	});

	it("should store display colours, keeping what is brighter than white", () => {
		const level = parseHDR(
			buildHDR(
				2,
				2,
				flat([
					[WHITE, SUN],
					[GREY, BLACK],
				]),
			),
		).mipmaps[0];

		// white stays exactly white
		assert.deepStrictEqual(pixelAt(level, 0, 0), [1, 1, 1]);
		assertNear(pixelAt(level, 1, 0), [display(16), display(8), 0]);
		assert.ok(pixelAt(level, 1, 0)[0] > 3);
		assertNear(pixelAt(level, 0, 1), [
			display(0.25),
			display(0.25),
			display(0.25),
		]);
		assert.deepStrictEqual(pixelAt(level, 1, 1), [0, 0, 0]);
	});

	it("should make the level chain from the linear light", () => {
		const result = parseHDR(
			buildHDR(
				4,
				2,
				flat([
					[WHITE, SUN, GREY, GREY],
					[GREY, BLACK, GREY, GREY],
				]),
			),
		);

		assert.deepStrictEqual(
			result.mipmaps.map((level) => {
				return [level.width, level.height];
			}),
			[
				[4, 2],
				[2, 1],
				[1, 1],
			],
		);
		// the mean of the light, then converted: not the mean of the colours
		assertNear(pixelAt(result.mipmaps[1], 0, 0), [
			display((1 + 16 + 0.25) / 4),
			display((1 + 8 + 0.25) / 4),
			display((1 + 0.25) / 4),
		]);
		assertNear(pixelAt(result.mipmaps[1], 1, 0), [
			display(0.25),
			display(0.25),
			display(0.25),
		]);
		assertNear(pixelAt(result.mipmaps[2], 0, 0), [
			display((1 + 16 + 0.25 * 5) / 8),
			display((1 + 8 + 0.25 * 5) / 8),
			display((1 + 0.25 * 5) / 8),
		]);
	});

	it("should make a chain down to one pixel of a size that is not a power of two", () => {
		const row = [WHITE, GREY, WHITE, GREY, WHITE];
		const result = parseHDR(buildHDR(5, 3, flat([row, row, row])));

		assert.deepStrictEqual(
			result.mipmaps.map((level) => {
				return [level.width, level.height];
			}),
			[
				[5, 3],
				[2, 1],
				[1, 1],
			],
		);
	});

	it("should count every pixel of an odd size, the last row and column too", () => {
		// white on the right and at the bottom alone, where halving by pairs
		// would leave it out
		const result = parseHDR(
			buildHDR(
				5,
				3,
				flat([
					[BLACK, BLACK, BLACK, BLACK, WHITE],
					[BLACK, BLACK, BLACK, BLACK, WHITE],
					[WHITE, WHITE, WHITE, WHITE, WHITE],
				]),
			),
		);

		// 7 white pixels of 15, each counting the same
		const mean = display(7 / 15);
		assertNear(pixelAt(result.mipmaps[2], 0, 0), [mean, mean, mean]);
	});

	it("should refuse a size no texture has, before making room for it", () => {
		assert.throws(() => {
			parseHDR(buildHDR(1, 1, flat([[WHITE]]), { size: "-Y 1 +X 40000" }));
		}, /Unsupported HDR file: 40000 x 1 is larger than a texture can be here \(32767\)/);
		assert.throws(() => {
			parseHDR(
				buildHDR(1, 1, flat([[WHITE]]), {
					size: "-Y 1 +X 99999999999999999999",
				}),
			);
		}, /Unsupported HDR file: .* is larger than a texture can be here/);
		// the renderer's own limit, when it gives one
		assert.throws(() => {
			parseHDR(buildHDR(8, 4, flat([[WHITE]]), { size: "-Y 4 +X 8" }), 4);
		}, /Unsupported HDR file: 8 x 4 is larger than a texture can be here \(4\)/);
		// 3000 rows, and the bytes of one
		assert.throws(() => {
			parseHDR(buildHDR(1, 1, flat([[WHITE]]), { size: "-Y 3000 +X 3000" }));
		}, /Invalid HDR file: truncated/);
	});

	it("should read the new run-length coding", () => {
		const rows = [[], []];
		for (let x = 0; x < 200; x++) {
			rows[0].push(x % 3 === 0 ? SUN : GREY);
			rows[1].push(x < 100 ? WHITE : BLACK);
		}
		const coded = parseHDR(buildHDR(200, 2, newRLE(rows)));
		const plain = parseHDR(buildHDR(200, 2, flat(rows)));

		assert.deepStrictEqual(coded, plain);
	});

	it("should read the runs of the new run-length coding", () => {
		// a row of one colour: each channel as a run of 12
		const pixels = [2, 2, 0, 12];
		for (const value of SUN) {
			pixels.push(128 + 12, value);
		}
		const coded = parseHDR(buildHDR(12, 1, pixels));
		const plain = parseHDR(buildHDR(12, 1, flat([new Array(12).fill(SUN)])));

		assert.deepStrictEqual(coded, plain);
	});

	it("should read the old run-length coding", () => {
		// one pixel, then it again 299 times: 43 + (1 << 8)
		const pixels = [...SUN, 1, 1, 1, 43, 1, 1, 1, 1, ...GREY, 1, 1, 1, 99];
		const row = [...new Array(300).fill(SUN), ...new Array(100).fill(GREY)];
		const coded = parseHDR(buildHDR(400, 1, pixels));
		const plain = parseHDR(buildHDR(400, 1, flat([row])));

		assert.deepStrictEqual(coded, plain);
	});

	it("should hold a value no texel reaches to the largest one", () => {
		// the largest light a file can hold, times 1024: a level made of it
		// is past the largest texel
		const level = parseHDR(buildHDR(1, 1, [255, 255, 255, 255])).mipmaps[0];

		assert.deepStrictEqual(pixelAt(level, 0, 0), [65408, 65408, 65408]);
		assert.strictEqual(level.data[0], 0xffffffff);
	});

	it("should round a value up into the next power of two", () => {
		// white and 255 / 256 of it: their mean is 0.9991 on display, which
		// nine bits round to 1
		const level = parseHDR(
			buildHDR(2, 1, flat([[WHITE, [255, 255, 255, 128]]])),
		).mipmaps[1];

		assert.deepStrictEqual(pixelAt(level, 0, 0), [1, 1, 1]);
	});

	it("should throw on a file that is not a Radiance picture", () => {
		assert.throws(() => {
			parseHDR(buildHDR(1, 1, WHITE, { signature: "P6" }));
		}, /Invalid HDR file: no Radiance signature/);
		assert.throws(() => {
			parseHDR(new ArrayBuffer(0));
		}, /Invalid HDR file: no Radiance signature/);
	});

	it("should throw on a pixel format other than RGBE", () => {
		assert.throws(() => {
			parseHDR(buildHDR(1, 1, WHITE, { format: "32-bit_rle_xyze" }));
		}, /Unsupported HDR file: FORMAT=32-bit_rle_xyze/);
	});

	it("should throw on rows in another order", () => {
		assert.throws(() => {
			parseHDR(buildHDR(1, 1, WHITE, { size: "+Y 1 +X 1" }));
		}, /Unsupported HDR file: its size must read "-Y height \+X width", got "\+Y 1 \+X 1"/);
	});

	it("should throw on a size of nothing", () => {
		assert.throws(() => {
			parseHDR(buildHDR(0, 4, []));
		}, /Invalid HDR file: a size of 0 x 4/);
	});

	it("should throw on a header cut short", () => {
		const whole = new Uint8Array(buildHDR(1, 1, WHITE));

		assert.throws(() => {
			parseHDR(whole.slice(0, 20).buffer);
		}, /Invalid HDR file: truncated header/);
		// the header's lines, and no size after them
		assert.throws(() => {
			parseHDR(whole.slice(0, whole.indexOf(0x2d)).buffer);
		}, /Invalid HDR file: truncated header/);
	});

	it("should throw on pixels cut short", () => {
		const rows = [new Array(16).fill(SUN), new Array(16).fill(GREY)];

		for (const pixels of [flat(rows), newRLE(rows)]) {
			for (const missing of [1, 5, pixels.length >> 1, pixels.length]) {
				assert.throws(() => {
					parseHDR(buildHDR(16, 2, pixels.slice(0, pixels.length - missing)));
				}, /Invalid HDR file: truncated/);
			}
		}
	});

	it("should throw on a run that leaves its row", () => {
		// the new coding: a run of 20 in a row of 12
		assert.throws(() => {
			parseHDR(buildHDR(12, 1, [2, 2, 0, 12, 128 + 20, 7, 0, 0]));
		}, /Invalid HDR file: a run past the end of its row/);
		// and a count of nothing, which would never end
		assert.throws(() => {
			parseHDR(buildHDR(12, 1, [2, 2, 0, 12, 0, 0, 0, 0]));
		}, /Invalid HDR file: a run past the end of its row/);
		// the old coding: the pixel before repeated past the end
		assert.throws(() => {
			parseHDR(buildHDR(4, 1, [...SUN, 1, 1, 1, 9]));
		}, /Invalid HDR file: a run past the end of its row/);
		// and with no pixel before it
		assert.throws(() => {
			parseHDR(buildHDR(4, 1, [1, 1, 1, 2, ...SUN, ...SUN]));
		}, /Invalid HDR file: a run past the end of its row/);
	});

	it("should throw on a row coded for another width", () => {
		assert.throws(() => {
			parseHDR(buildHDR(12, 1, [2, 2, 0, 16, 128 + 16, 7, 0, 0]));
		}, /Invalid HDR file: a row of another width/);
	});
});
