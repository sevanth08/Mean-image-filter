import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io

st.set_page_config(
    page_title="PixelMean - Custom Kernel Filter",
    page_icon="🖼️",
    layout="wide"
)

st.title("PixelMean - Custom Kernel Image Filtering")
st.write("Upload an image, choose a kernel size, edit its values, and apply the filter.")

uploaded_file = st.file_uploader(
    "Upload your image",
    type=["jpg", "jpeg", "png"]
)

kernel_size = st.selectbox("Choose Kernel Size", [3, 5, 7], index=0)

st.subheader("Edit Kernel Values")
st.write("Change the numbers below. Each number determines how much a neighbouring pixel contributes to the output.")

kernel_values = []
for i in range(kernel_size):
    cols = st.columns(kernel_size)
    row_values = []
    for j in range(kernel_size):
        with cols[j]:
            value = st.number_input(
                f"({i + 1},{j + 1})",
                value=1.0,
                step=0.1,
                format="%.3f",
                key=f"kernel_{kernel_size}_{i}_{j}"
            )
            row_values.append(value)
    kernel_values.append(row_values)

kernel = np.array(kernel_values, dtype=np.float32)
st.write("Your entered kernel:")
st.dataframe(kernel, use_container_width=True)

normalize = st.checkbox("Normalize kernel (divide each value by the sum)", value=True)
kernel_sum = float(np.sum(kernel))

if normalize and abs(kernel_sum) > 1e-8:
    kernel_used = kernel / kernel_sum
    st.success("Kernel normalized successfully.")
elif normalize:
    kernel_used = kernel
    st.warning("The kernel sum is zero, so normalization is not possible. Original values will be used.")
else:
    kernel_used = kernel

st.write("Kernel used for filtering:")
st.dataframe(kernel_used, use_container_width=True)

border_option = st.selectbox(
    "Select Border Handling",
    ["Replicate", "Reflect", "Zero Padding"]
)

border_types = {
    "Replicate": cv2.BORDER_REPLICATE,
    "Reflect": cv2.BORDER_REFLECT,
    "Zero Padding": cv2.BORDER_CONSTANT
}

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")
        original = np.array(image)

        st.subheader("Original Image")
        st.image(original, caption="Original Image", use_container_width=True)

        if st.button("Apply Custom Kernel", type="primary"):
            image_float = original.astype(np.float32)
            filtered = cv2.filter2D(
                image_float,
                cv2.CV_32F,
                kernel_used,
                borderType=border_types[border_option]
            )
            filtered = np.clip(filtered, 0, 255).round().astype(np.uint8)

            st.subheader("Filtering Results")
            col1, col2 = st.columns(2)
            with col1:
                st.image(original, caption="Original Image", use_container_width=True)
            with col2:
                st.image(filtered, caption="Filtered Image", use_container_width=True)

            output = io.BytesIO()
            Image.fromarray(filtered).save(output, format="PNG")

            st.download_button(
                label="Download Processed Image",
                data=output.getvalue(),
                file_name="custom_filtered_image.png",
                mime="image/png"
            )
            st.success("Custom kernel filtering completed!")

    except Exception as error:
        st.error(f"Could not process this image: {error}")
else:
    st.info("Upload an image to start filtering.")
