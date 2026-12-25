# jpegfix

Repairs JPEG photos with damaged data, including many that no viewer can open. The input file is never changed.

    pip install numpy pillow
    python3 jpegfix.py "photo.jpg" -o repaired
    python3 jpegfix.py "photo.jpg" -o repaired --reference "good photo.jpg"

`--reference` is an undamaged photo from the same camera at the same size and orientation. It helps when the header is destroyed. Files where nothing usable is left are refused with a message.

## Output files

- `-thumbnail.jpg`: the embedded thumbnail, if one survives.
- `-recovered-only.jpg`: the full-size picture with lost areas left grey.
- `-repaired.jpg`: the same, with lost areas filled from the enlarged thumbnail, so those are blurry. Only written when a thumbnail survives.
- `-blended.jpg`: the same, with lost areas blended from the picture above and below them, and the thumbnail if there is one. This looks best, but the filled areas are a guess.
- `-filled-areas-marked.png`: the blended picture with every filled area tinted pink.
- `-report.json`: what was recovered, where it was placed, and which header parts were rebuilt.

## How it works

1. If the header is damaged, it collects the parts that survive. It replaces the rest from the reference photo, the EXIF data, the standard JPEG tables, or by working them out from the picture data.
2. It finds damaged stretches by looking for byte values that cannot occur in JPEG data, and for long runs of one repeated byte.
3. It picks up the block boundaries again after each stretch and cuts off the noise.
   In files with restart markers (many cameras write them), each marker resets the colour and numbers its position, so those pieces need less guessing.
4. It places all recovered pieces together, using the thumbnail, the pixel lines on either side of each gap, the picture's edges and the number of bytes lost. This fixes slipped rows.
5. It corrects each piece's colour to match the thumbnail or its neighbours.
6. It writes a new JPEG from the original compressed blocks, without recompressing them.

## Limits

- Scrambled bytes cannot be reconstructed. Those areas are blended, come from the thumbnail or stay grey, depending on the output file.
- If the header, the thumbnail and the start of the picture data are all lost, overall brightness and tint are a guess. Correct them in a photo editor.
- If the quantisation tables are lost and no reference is given, contrast and fine detail are approximate.
- If the start of the file has been cut off, the picture comes out shorter by the missing rows.
- With a destroyed header, the photo must use the standard Huffman tables. Many cameras do; files saved with "optimised" compression do not.
- Progressive JPEGs are not handled yet.
- In files with restart markers, a stretch between two markers is kept only if it is undamaged.
- Two photos from the same camera can use different quality tables. If a `--reference` result has harsh or flat contrast, try another reference photo.
- Without a thumbnail, a slip hidden inside an undamaged-looking stretch is not detected.
