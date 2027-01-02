/**
 * Radiance HDR file format parser (`.hdr`, RGBE pixels).
 *
 * A text header, ended by an empty line:
 *   #?RADIANCE                 the signature (or any other `#?` program name)
 *   FORMAT=32-bit_rle_rgbe     the pixel format (XYZE is not read)
 * then the size, `-Y <height> +X <width>`, and the rows, top first. Each
 * pixel is four bytes: three mantissas and a shared exponent. A row is stored
 * flat, with the old run-length coding (a pixel of 1, 1, 1, n repeats the one
 * before it n times) or with the new one (a row starts 2, 2, width, then each
 * of the four channels on its own, run-length coded).
 *
 * The colours of the file are linear light. The engine draws in display
 * colours, so every level is stored converted, by `toDisplay`, with the
 * values above 1 kept: `RGB9_E5` texels (three 9-bit mantissas and a shared
 * exponent, in 32 bits), with the level chain worked out here from the linear
 * colours, each level converted after (a rough surface reflects the smaller
 * levels).
 */

const RGB9_E5 = 0x8c3d;
// the largest value an RGB9_E5 texel holds: 511 * 2^7
const LARGEST = 65408;

// for each exponent and mantissa (exponent << 8 | mantissa): the light they
// stand for, mantissa * 2^(exponent - 136), and its display value. Filled by
// the first file parsed.
let LIGHT;
let SHOWN;

const float32 = new Float32Array(1);
const bits32 = new Uint32Array(float32.buffer);

/**
 * Three values of 0 or more as one RGB9_E5 texel: nine bits each, times the
 * power of two the largest of them needs.
 * @param {number} r - red
 * @param {number} g - green
 * @param {number} b - blue
 * @returns {number} the 32 bits of the texel
 */
function toTexel(r, g, b) {
	r = Math.min(r, LARGEST);
	g = Math.min(g, LARGEST);
	b = Math.min(b, LARGEST);
	float32[0] = Math.max(r, g, b);
	let exponent = Math.max((bits32[0] >>> 23) - 127, -16) + 16;
	let scale = 2 ** (24 - exponent);
	// the largest rounds up to the next power of two
	if (Math.round(float32[0] * scale) === 512) {
		exponent++;
		scale /= 2;
	}
	return (
		(Math.round(r * scale) |
			(Math.round(g * scale) << 9) |
			(Math.round(b * scale) << 18) |
			(exponent << 27)) >>>
		0
	);
}

/**
 * Linear light as the display colour the rest of a scene is drawn in: the
 * sRGB curve, which goes on above white.
 * @param {number} linear - the linear value, 0 or more
 * @returns {number} the display value, above 1 for what is brighter than white
 */
function toDisplay(linear) {
	return linear <= 0.0031308
		? linear * 12.92
		: 1.055 * linear ** (1 / 2.4) - 0.055;
}

/**
 * Read one row of pixels.
 * @param {Uint8Array} bytes - the file
 * @param {number} pos - where the row starts
 * @param {number} width - the pixels in a row
 * @param {Uint8Array} row - receives the row, four bytes a pixel
 * @returns {number} where the next row starts
 */
function readRow(bytes, pos, width, row) {
	const end = bytes.length;
	if (
		width >= 8 &&
		width < 32768 &&
		bytes[pos] === 2 &&
		bytes[pos + 1] === 2 &&
		(bytes[pos + 2] & 0x80) === 0
	) {
		if (((bytes[pos + 2] << 8) | bytes[pos + 3]) !== width) {
			throw new Error("Invalid HDR file: a row of another width");
		}
		pos += 4;
		for (let channel = 0; channel < 4; channel++) {
			let x = 0;
			while (x < width) {
				if (pos >= end) {
					throw new Error("Invalid HDR file: truncated");
				}
				let count = bytes[pos++];
				const run = count > 128;
				if (run) {
					count -= 128;
				}
				if (count === 0 || x + count > width) {
					throw new Error("Invalid HDR file: a run past the end of its row");
				}
				if (pos + (run ? 1 : count) > end) {
					throw new Error("Invalid HDR file: truncated");
				}
				while (count-- > 0) {
					row[x++ * 4 + channel] = bytes[run ? pos : pos++];
				}
				if (run) {
					pos++;
				}
			}
		}
		return pos;
	}
	// flat, or the old coding: a run grows by 8 bits with each run pixel
	// that follows another
	let x = 0;
	let shift = 0;
	while (x < width) {
		if (pos + 4 > end) {
			throw new Error("Invalid HDR file: truncated");
		}
		if (bytes[pos] === 1 && bytes[pos + 1] === 1 && bytes[pos + 2] === 1) {
			let count = bytes[pos + 3] * 2 ** shift;
			if (x === 0 || x + count > width) {
				throw new Error("Invalid HDR file: a run past the end of its row");
			}
			while (count-- > 0) {
				row.copyWithin(x * 4, x * 4 - 4, x * 4);
				x++;
			}
			shift += 8;
		} else {
			row[x * 4] = bytes[pos];
			row[x * 4 + 1] = bytes[pos + 1];
			row[x * 4 + 2] = bytes[pos + 2];
			row[x * 4 + 3] = bytes[pos + 3];
			x++;
			shift = 0;
		}
		pos += 4;
	}
	return pos;
}

/**
 * A level of linear light as the GPU takes it: display colours, as texels.
 * @param {Float32Array} linear - the linear values, three a pixel
 * @returns {Uint32Array} the texels
 */
function toTexels(linear) {
	const texels = new Uint32Array(linear.length / 3);
	for (let i = 0; i < texels.length; i++) {
		texels[i] = toTexel(
			toDisplay(linear[i * 3]),
			toDisplay(linear[i * 3 + 1]),
			toDisplay(linear[i * 3 + 2]),
		);
	}
	return texels;
}

/**
 * How one side of a level folds into half its size: for each smaller pixel,
 * the first of the pixels it covers and the share of that one and the next
 * two. Two halves, or three shares where an odd size leaves a pixel over, so
 * that every pixel counts, and counts the same.
 * @param {number} size - the side
 * @param {number} half - the smaller side
 * @returns {Float32Array} four values a smaller pixel: the index, three shares
 */
function fold(size, half) {
	const taps = new Float32Array(half * 4);
	for (let i = 0; i < half; i++) {
		taps[i * 4] = Math.min(i * 2, size - 1);
		if (size === 1) {
			taps[i * 4 + 1] = 1;
		} else if (size % 2 === 0) {
			taps[i * 4 + 1] = taps[i * 4 + 2] = 0.5;
		} else {
			taps[i * 4 + 1] = (half - i) / size;
			taps[i * 4 + 2] = half / size;
			taps[i * 4 + 3] = (i + 1) / size;
		}
	}
	return taps;
}

/**
 * The next smaller level: each pixel the mean of those it covers.
 * @param {Float32Array} source - the level, three values a pixel
 * @param {number} width - its width
 * @param {number} height - its height
 * @param {number} halfWidth - the smaller level's width
 * @param {number} halfHeight - the smaller level's height
 * @returns {Float32Array} the smaller level
 */
function halve(source, width, height, halfWidth, halfHeight) {
	const out = new Float32Array(halfWidth * halfHeight * 3);
	const across = fold(width, halfWidth);
	const down = fold(height, halfHeight);
	for (let y = 0, o = 0; y < halfHeight; y++) {
		for (let x = 0; x < halfWidth; x++) {
			for (let c = 0; c < 3; c++, o++) {
				// share by share, so that the largest values do not overflow
				let sum = 0;
				for (let j = 1; j < 4 && down[y * 4 + j] > 0; j++) {
					const line = (down[y * 4] + j - 1) * width;
					for (let i = 1; i < 4 && across[x * 4 + i] > 0; i++) {
						sum +=
							source[(line + across[x * 4] + i - 1) * 3 + c] *
							down[y * 4 + j] *
							across[x * 4 + i];
					}
				}
				out[o] = sum;
			}
		}
	}
	return out;
}

/**
 * Parse a Radiance HDR file into an RGB9_E5 texture with its level chain.
 * @param {ArrayBuffer} data - the raw HDR file data
 * @param {number} [maxSize=32767] - the largest side the renderer takes as a
 * texture; a larger image is refused before room is made for it
 * @returns {CompressedImage} the texture, its levels ready for the GPU
 * @ignore
 * @internal
 */
export function parseHDR(data, maxSize = 0x7fff) {
	const bytes = new Uint8Array(data);
	let pos = 0;
	const readLine = () => {
		const end = bytes.indexOf(0x0a, pos);
		if (end === -1) {
			throw new Error("Invalid HDR file: truncated header");
		}
		const line = new TextDecoder().decode(bytes.subarray(pos, end));
		pos = end + 1;
		return line.trim();
	};

	if (bytes[0] !== 0x23 || bytes[1] !== 0x3f) {
		throw new Error("Invalid HDR file: no Radiance signature");
	}
	for (let line = readLine(); line !== ""; line = readLine()) {
		if (line.startsWith("FORMAT=") && line !== "FORMAT=32-bit_rle_rgbe") {
			throw new Error(`Unsupported HDR file: ${line}`);
		}
	}
	const sizeLine = readLine();
	const size = /^-Y (\d+) \+X (\d+)$/.exec(sizeLine);
	if (size === null) {
		throw new Error(
			`Unsupported HDR file: its size must read "-Y height +X width", got "${sizeLine}"`,
		);
	}
	let width = Number(size[2]);
	let height = Number(size[1]);
	if (width === 0 || height === 0) {
		throw new Error(`Invalid HDR file: a size of ${width} x ${height}`);
	}
	if (width > maxSize || height > maxSize) {
		throw new Error(
			`Unsupported HDR file: ${width} x ${height} is larger than a texture can be here (${maxSize})`,
		);
	}
	// before making room for it: a row takes eight bytes at the very least
	if (height * Math.min(width * 4, 8) > bytes.length - pos) {
		throw new Error("Invalid HDR file: truncated");
	}

	if (LIGHT === undefined) {
		LIGHT = new Float32Array(65536);
		// an exponent of 0 is black, whatever the mantissas
		for (let i = 256; i < 65536; i++) {
			LIGHT[i] = (i & 0xff) * 2 ** ((i >> 8) - 136);
		}
		SHOWN = LIGHT.map(toDisplay);
	}
	// the file's own level, and its light for the smaller ones
	let linear = new Float32Array(width * height * 3);
	const texels = new Uint32Array(width * height);
	const row = new Uint8Array(width * 4);
	for (let y = 0, i = 0, t = 0; y < height; y++) {
		pos = readRow(bytes, pos, width, row);
		for (let x = 0; x < width; x++, i += 3) {
			const exponent = row[x * 4 + 3] << 8;
			const r = exponent | row[x * 4];
			const g = exponent | row[x * 4 + 1];
			const b = exponent | row[x * 4 + 2];
			linear[i] = LIGHT[r];
			linear[i + 1] = LIGHT[g];
			linear[i + 2] = LIGHT[b];
			texels[t++] = toTexel(SHOWN[r], SHOWN[g], SHOWN[b]);
		}
	}

	const image = {
		mipmaps: [{ data: texels, width, height }],
		width,
		height,
		format: RGB9_E5,
		compressed: true,
		generateMipmap: false,
	};
	while (width > 1 || height > 1) {
		const halfWidth = Math.max(1, width >> 1);
		const halfHeight = Math.max(1, height >> 1);
		linear = halve(linear, width, height, halfWidth, halfHeight);
		width = halfWidth;
		height = halfHeight;
		image.mipmaps.push({ data: toTexels(linear), width, height });
	}
	return image;
}
