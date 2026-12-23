"""Visual feedback for a static preview, outside the Blender process."""
from PIL import Image, ImageChops, ImageStat

from .models import image_data_url


def feedback(reference, directory, output, detail):
    preview = directory / 'frame-001.jpg'
    if not preview.is_file():
        if detail.get('ok'):
            raise ValueError('Missing first frame')
        return output
    with Image.open(preview) as rendered, Image.open(reference) as original:
        target = original.convert('RGB').resize(rendered.size, Image.Resampling.LANCZOS)
        reconstruction = rendered.convert('RGB')
        difference = ImageChops.difference(target, reconstruction)
    comparison = Image.new('RGB', (target.width * 3, target.height))
    for index, panel in enumerate((target, reconstruction, difference)):
        comparison.paste(panel, (index * target.width, 0))
    comparison.save(directory / 'comparison.png')
    diff_path = directory / 'difference.png'
    difference.save(diff_path)
    detail['mse'] = sum(ImageStat.Stat(difference).sum2) / (3 * target.width * target.height * 255**2)
    text = output.partition('<MSWEA_MULTIMODAL_CONTENT>')[0].rstrip()
    parts = [f"RGB MSE (0..1): {detail['mse']:.10g}", text]
    for caption, path in [('Original reference', reference), ('Reconstructed frame 1', preview),
                          ('Absolute RGB difference', diff_path)]:
        parts.extend([caption, '<MSWEA_MULTIMODAL_CONTENT><CONTENT_TYPE>image_url</CONTENT_TYPE>'
                      + image_data_url(path) + '</MSWEA_MULTIMODAL_CONTENT>'])
    return '\n'.join(parts)
