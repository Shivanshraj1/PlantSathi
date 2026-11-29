from PIL import Image

for name in ["Planthome", "scan"]:
    im = Image.open(f"assets/{name}.png").convert("RGB")
    im.thumbnail((1280, 720))
    canvas = Image.new("RGB", (1280, 720), (237, 244, 232))
    canvas.paste(im, ((1280 - im.width) // 2, (720 - im.height) // 2))
    canvas.save(f"assets/{name}-fit.png")
