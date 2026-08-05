"""Generate synthetic cog nametag images for template matching.

Recreates the in-game cog nametag: a rounded white semi-transparent panel
with three centered lines of black text (name / department / "Level N") in
VT Portable Remington -- the font TTR itself uses for suits (extracted from
phase_3.mf into fonts/vtRemingtonPortable.ttf).

Tags are rendered once at high resolution, then downscaled to the requested
panel heights so small templates get the same antialiasing softness as
distant in-game tags.

Output (default nametag_templates/):
    <dept>_<name>_lv<level>_h<height>.png     RGBA, transparent outside panel

Run:  python generate_nametags.py
      python generate_nametags.py --heights 20 32 48 --levels-per-cog 1
"""

import argparse
import itertools
import os

from ttbot.paths import FONTS, NAMETAG_TEMPLATES

from PIL import Image, ImageDraw, ImageFont

FONT_PATH = str(FONTS / 'vtRemingtonPortable.ttf')

# name -> (dept, tier). Level range for a tier-t cog is t..t+4.
COGS = {
    'Sellbot': ['Cold Caller', 'Telemarketer', 'Name Dropper', 'Glad Hander',
                'Mover & Shaker', 'Two-Face', 'The Mingler', 'Mr. Hollywood'],
    'Cashbot': ['Short Change', 'Penny Pincher', 'Tightwad', 'Bean Counter',
                'Number Cruncher', 'Money Bags', 'Loan Shark', 'Robber Baron'],
    'Lawbot':  ['Bottom Feeder', 'Bloodsucker', 'Double Talker', 'Ambulance Chaser',
                'Back Stabber', 'Spin Doctor', 'Legal Eagle', 'Big Wig'],
    'Bossbot': ['Flunky', 'Pencil Pusher', 'Yesman', 'Micromanager',
                'Downsizer', 'Head Hunter', 'Corporate Raider', 'The Big Cheese'],
}

# Panel geometry measured from real 800x600 screenshots (test_images,
# "Tightwad/Cashbot/Level 3" tag): line pitch = 1.25x the ink height of an
# ascender+descender pair -- much tighter than the font's own metrics --
# padding ~0.3 line pitches, gently rounded corners. The game also draws the
# glyphs ~6% wider per line pitch than Pillow does, hence H_STRETCH.
RENDER_FONT_SIZE = 48            # hi-res master; variants are downscaled from it
LINE_PITCH_FRAC = 1.25           # pitch / glyph ink height ('Tg')
PAD_X_FRAC = 0.33                # of line pitch
PAD_Y_FRAC = 0.30
CORNER_FRAC = 0.45
H_STRETCH = 1.06
SPACE_ADV_FRAC = 0.4             # the game's space advance / monospace cell:
                                 # Panda3D uses its own narrow space, not the
                                 # font's full cell ("Level 3" and "Bottom
                                 # Feeder" gaps both measure ~0.4 cells)
PANEL_ALPHA = 230                # ~90% opacity (user's in-game nametag setting)
INK = (0, 0, 0, 255)


def render_nametag(name, dept, level, font_size=RENDER_FONT_SIZE,
                   panel_alpha=PANEL_ALPHA):
    """Render one tag at font_size -> RGBA Image (transparent margin of 0)."""
    font = ImageFont.truetype(FONT_PATH, font_size)
    lines = [name, dept, f'Level {level}']

    # Layout in ink space: 'Tg' spans ascender to descender, giving the
    # glyph-block height each line occupies; the game packs lines at 1.25x
    # that. getbbox()[1] is the gap between the draw anchor ('la'/'ma' top)
    # and the first ink row -- subtract it so ink lands where intended.
    ref = font.getbbox('Tg')
    glyph_h = ref[3] - ref[1]
    ink_top = ref[1]
    pitch = round(LINE_PITCH_FRAC * glyph_h)
    space_adv = SPACE_ADV_FRAC * font.getlength(' ')

    def line_width(text):
        words = text.split(' ')
        return (sum(font.getlength(w) for w in words)
                + space_adv * (len(words) - 1))

    pad_x = round(PAD_X_FRAC * pitch)
    pad_y = round(PAD_Y_FRAC * pitch)
    panel_w = round(max(line_width(t) for t in lines)) + 2 * pad_x
    panel_h = 2 * pitch + glyph_h + 2 * pad_y

    img = Image.new('RGBA', (panel_w, panel_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([0, 0, panel_w - 1, panel_h - 1],
                           radius=round(CORNER_FRAC * pitch),
                           fill=(255, 255, 255, panel_alpha))
    for i, text in enumerate(lines):
        y = pad_y + i * pitch - ink_top
        x = (panel_w - line_width(text)) / 2
        for word in text.split(' '):
            draw.text((x, y), word, font=font, fill=INK, anchor='la')
            x += font.getlength(word) + space_adv
    return img.resize((round(img.width * H_STRETCH), img.height), Image.LANCZOS)


def scaled_variant(master, target_h):
    """Downscale a hi-res tag to target panel height (antialiased)."""
    w = max(1, round(master.width * target_h / master.height))
    return master.resize((w, target_h), Image.LANCZOS)


def slug(s):
    return s.lower().replace(' & ', '-').replace(' ', '-').replace('.', '').replace('&', '-')


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', default=str(NAMETAG_TEMPLATES))
    ap.add_argument('--heights', type=int, nargs='+', default=[18, 24, 32, 44, 60, 90],
                    help='panel pixel heights to emit (detector accepts 14-130)')
    ap.add_argument('--levels-per-cog', type=int, default=5, choices=range(1, 6),
                    help='how many of the 5 valid levels to emit per cog (from lowest)')
    ap.add_argument('--alpha', type=int, default=PANEL_ALPHA,
                    help='panel alpha 0-255 (230 = the 90%% in-game setting)')
    ap.add_argument('--flat', action='store_true',
                    help='composite onto opaque white instead of keeping alpha')
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    count = 0
    for dept, names in COGS.items():
        for tier, name in enumerate(names, start=1):
            levels = range(tier, tier + args.levels_per_cog)
            for level in levels:
                master = render_nametag(name, dept, level, panel_alpha=args.alpha)
                if args.flat:
                    flat = Image.new('RGBA', master.size, (255, 255, 255, 255))
                    master = Image.alpha_composite(flat, master)
                for h in args.heights:
                    out = scaled_variant(master, h)
                    fname = f'{dept.lower()}_{slug(name)}_lv{level}_h{h}.png'
                    out.save(os.path.join(args.out, fname))
                    count += 1
    print(f'{count} templates -> {args.out}/')


if __name__ == '__main__':
    main()
