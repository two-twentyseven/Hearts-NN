from setuptools import Extension, setup

setup(
    ext_modules=[
        Extension(
            "hearts.perfect._fast",
            sources=["csrc/hearts_fast.c"],
            depends=["csrc/tree.inc"],
            extra_compile_args=["-O3", "-std=c11"],
        )
    ]
)
