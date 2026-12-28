# -*- mode: python ; coding: utf-8 -*-

from PyInstaller.utils.hooks import collect_dynamic_libs


binaries = [('native/bin/hd_worker.exe', 'native/bin')]
_seen_binaries = set(binaries)
for _entry in collect_dynamic_libs('onnxruntime'):
    if _entry not in _seen_binaries:
        binaries.append(_entry)
        _seen_binaries.add(_entry)

a = Analysis(
    ['src\\meikipop\\main.py'],
    pathex=[],
    binaries=binaries,
    datas=[
        ('src/meikipop/ocr/providers/glensv2/provider.py', 'meikipop/ocr/providers/glensv2'),
        ('src/meikipop/ocr/providers/glensv2/lens_betterproto.py', 'meikipop/ocr/providers/glensv2'),
        ('src/meikipop/ocr/providers/glensv2/__init__.py', 'meikipop/ocr/providers/glensv2'),
        ('src/meikipop/ocr/providers/owocr/provider.py', 'meikipop/ocr/providers/owocr'),
        ('src/meikipop/ocr/providers/owocr/__init__.py', 'meikipop/ocr/providers/owocr'),
        ('src/meikipop/ocr/providers/meikiocr/provider.py', 'meikipop/ocr/providers/meikiocr'),
        ('src/meikipop/ocr/providers/meikiocr/__init__.py', 'meikipop/ocr/providers/meikiocr'),
        ('src/meikipop/ocr/providers/screenai/provider.py', 'meikipop/ocr/providers/screenai'),
        ('src/meikipop/ocr/providers/screenai/chrome_screen_ai_pb2.py', 'meikipop/ocr/providers/screenai'),
        ('src/meikipop/ocr/providers/screenai/view_hierarchy_pb2.py', 'meikipop/ocr/providers/screenai'),
        ('src/meikipop/ocr/providers/screenai/__init__.py', 'meikipop/ocr/providers/screenai'),
        ('src/meikipop/ocr/providers/mida_vocr6/__init__.py', 'meikipop/ocr/providers/mida_vocr6'),
        ('src/meikipop/ocr/providers/mida_vocr6/mida_detector.py', 'meikipop/ocr/providers/mida_vocr6'),
        ('src/meikipop/ocr/providers/mida_vocr6/line_crops.py', 'meikipop/ocr/providers/mida_vocr6'),
        ('src/meikipop/ocr/providers/mida_vocr6/models.py', 'meikipop/ocr/providers/mida_vocr6'),
        ('src/meikipop/ocr/providers/mida_vocr6/provider.py', 'meikipop/ocr/providers/mida_vocr6'),
        ('src/meikipop/ocr/providers/mida_vocr6/vocr_onnx.py', 'meikipop/ocr/providers/mida_vocr6'),
        ('src/meikipop/ocr/providers/ppocrv6_manga/__init__.py', 'meikipop/ocr/providers/ppocrv6_manga'),
        ('src/meikipop/ocr/providers/ppocrv6_manga/provider.py', 'meikipop/ocr/providers/ppocrv6_manga'),
        ('src/meikipop/ocr/providers/ppocrv6_manga/furigana_clf.npz', 'meikipop/ocr/providers/ppocrv6_manga'),
        ('src/meikipop/ocr/providers/__init__.py', 'meikipop/ocr/providers'),
        ('src/meikipop/resources/icon.ico', 'meikipop/resources'),
        ('src/meikipop/resources/icon.inactive.ico', 'meikipop/resources'),
        ('src/meikipop/scripts/deconjugator.json', 'meikipop/scripts'),
    ],
    hiddenimports=['meikipop.ocr.providers.glensv2', 'meikipop.ocr.providers.owocr', 'meikipop.ocr.providers.meikiocr', 'meikipop.ocr.providers.screenai', 'meikipop.ocr.providers.mida_vocr6', 'meikipop.ocr.providers.ppocrv6_manga', 'meikipop.dictionary.hoshidicts_backend', 'cv2', 'pyclipper', 'shapely', 'shapely.geometry'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='meikipop',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    icon='src\\meikipop\\resources\\icon.ico',
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)