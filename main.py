from io import BytesIO

import requests
import streamlit as st
from huggingface_hub import InferenceClient

import config
from hf import generate_response


MODEL_ID = "stabilityai/stable-diffusion-3-medium-diffusers"

FILTER_API_URL = "https://filters-zeta.vercel.app/api/filter"

ENHANCE_SYS = """
You are a prompt enhancer for a text-to-image AI.

Improve the user's image prompt.

Return ONLY the enhanced prompt.

Add useful details such as:
- subject
- style
- lighting
- camera angle
- background
- colors
- atmosphere

Keep the prompt safe and suitable for image generation.
"""

NEGATIVE = """
low quality, blurry, bad anatomy, disfigured, poorly drawn,
deformed, ugly, duplicate, watermark, text, error,
missing fingers, extra digit, fewer digits, cropped,
worst quality
"""

img_client = InferenceClient(
    provider="hf-inference",
    api_key=config.HF_API_KEY
)


def check_prompt_with_filter_api(prompt: str):
    try:
        response = requests.post(
            FILTER_API_URL,
            json={"prompt": prompt},
            timeout=10
        )

        response.raise_for_status()

        data = response.json()

        if not isinstance(data, dict):
            return {
                "ok": False,
                "reason": "Invalid filter API response"
            }

        return data

    except Exception as e:
        return {
            "ok": False,
            "reason": f"Error checking prompt with filter API: {e}"
        }


def enhance_prompt(raw: str) -> str:
    out = generate_response(
        f"{ENHANCE_SYS}\nUser prompt: {raw}",
        temperature=0.4,
        max_tokens=220
    )

    return (out or raw).strip()


def gen_image(prompt: str):

    filter_result = check_prompt_with_filter_api(prompt)

    if not filter_result.get("ok"):
        return (
            None,
            f"❌ Prompt blocked by safety filter. "
            f"{filter_result.get('reason', 'Unsafe prompt')}"
        )

    try:
        image = img_client.text_to_image(
            prompt=prompt,
            model=MODEL_ID
        )

        return image, None

    except Exception as e:
        msg = str(e)

        if (
            "402" in msg
            or "Payment Required" in msg
            or "pre-paid credits" in msg
        ):
            return (
                None,
                "❌ Image backend requires credits or this model "
                "is not available on Hugging Face Inference.\n\n"
                f"Raw error: {msg}"
            )

        if "404" in msg or "Not Found" in msg:
            return (
                None,
                "❌ Model is not served by this Hugging Face "
                "Inference provider route.\n\n"
                f"Raw error: {msg}"
            )

        return (
            None,
            f"❌ Error during image generation:\n{msg}"
        )


def main():

    st.set_page_config(
        page_title="Safe AI Generator",
        layout="centered"
    )

    st.title("🎨 Safe AI Generator")

    st.info(
        "Flow: Enter a prompt → enhance it → check it with "
        "the safety API → generate the image."
    )

    with st.form("image_form"):

        raw = st.text_area(
            "Image Description",
            height=120,
            placeholder=(
                "Example: A cozy cabin in snowy mountains "
                "at sunrise, cinematic lighting"
            )
        )

        submit = st.form_submit_button("Generate Image")

    if submit:

        raw = raw.strip()

        if not raw:
            st.warning("⚠️ Please enter an image description.")
            return

        with st.spinner("Checking prompt safety..."):
            raw_check = check_prompt_with_filter_api(raw)

        if not raw_check.get("ok"):
            st.error(
                f"❌ Prompt blocked. "
                f"{raw_check.get('reason', 'Unsafe prompt')}"
            )
            return

        with st.spinner("✨ Enhancing your prompt..."):
            final_prompt = enhance_prompt(raw)

        with st.spinner("Checking enhanced prompt..."):
            enhanced_check = check_prompt_with_filter_api(final_prompt)

        if not enhanced_check.get("ok"):
            st.error(
                f"❌ Enhanced prompt blocked. "
                f"{enhanced_check.get('reason', 'Unsafe prompt')}"
            )
            return

        st.markdown("### ✨ Enhanced Prompt")
        st.code(final_prompt)

        with st.spinner("🎨 Generating image..."):
            img, err = gen_image(final_prompt)

        if err:
            st.error(err)
            return

        st.session_state.generated_image = img

        st.image(
            img,
            caption="Generated Image",
            use_container_width=True
        )

    img = st.session_state.get("generated_image")

    if img:

        buffer = BytesIO()

        img.save(
            buffer,
            format="PNG"
        )

        st.download_button(
            label="⬇️ Download Image",
            data=buffer.getvalue(),
            file_name="ai_generated_image.png",
            mime="image/png"
        )


if __name__ == "__main__":
    main()