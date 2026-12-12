"""
title: Nano Banana 3 (Google, optional)
author: HOLLER AI
version: 5.0.0
description: OPTIONAL second image engine - Google Nano Banana 3. Use ONLY when the user asks
             for Nano Banana / Gemini / Google images. Default image requests use the built-in image
             generation (OpenAI GPT Image 2.6). Runs through Sidekik Workspace's own image pipeline
             (the "Google Gemini (Nano Banana)" image connection), so images are saved and shown in
             chat exactly like built-in images. Makes a brand-new image unless the user attached an
             image to their latest message, which it then edits.
"""

from typing import Optional, Callable, Any

from pydantic import BaseModel, Field


class Tools:
    class Valves(BaseModel):
        model_id: str = Field(
            default="2c6b1601-74ee-4851-b655-178e62af5816:gemini-nano-banana-3",
            description="Image model id (<image connection id>:<model>) from Admin > Settings > Images",
        )

    def __init__(self):
        self.valves = self.Valves()

    @staticmethod
    def _latest_user_images(messages: list) -> list[str]:
        users = [m for m in (messages or []) if m.get("role") == "user"]
        if not users:
            return []
        out = []
        content = users[-1].get("content")
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "image_url":
                    url = (item.get("image_url") or {}).get("url")
                    if url:
                        out.append(url)
        return out[:3]

    async def nano_banana_image(
        self,
        prompt: str,
        __request__=None,
        __user__: dict = None,
        __messages__: list = None,
        __chat_id__: str = None,
        __message_id__: str = None,
        __event_emitter__: Optional[Callable[[dict], Any]] = None,
    ) -> str:
        """
        OPTIONAL: generate or edit an image with Google Nano Banana 3 (Gemini).
        Call this ONLY when the user explicitly asks for Nano Banana, Gemini or Google image generation.
        For every other image request use the built-in image generation (OpenAI GPT Image 2.6), not this tool.
        Always makes a brand-new image from the prompt. Earlier images in the chat are NOT used.
        Only an image the user attached to their latest message is used as input for editing.
        The image is shown to the user automatically; do not repeat it as markdown.

        :param prompt: Description of the image to make, or of the change to make to the attached image
        :return: Status and the saved image URL(s)
        """
        import json
        from open_webui.models.users import UserModel
        from open_webui.models.chats import Chats
        from open_webui.routers.images import image_generations, image_edits, CreateImageForm, EditImageForm
        from open_webui.utils.chat_id import is_saved_chat_id

        if __request__ is None:
            return json.dumps({"error": "Request context not available"})
        if not isinstance(prompt, str) or not prompt.strip():
            return json.dumps({"error": "Please provide a text prompt"})

        async def status(text, done=False):
            if __event_emitter__:
                await __event_emitter__({"type": "status", "data": {"description": text, "done": done}})

        try:
            user = UserModel(**__user__) if __user__ else None
            inputs = self._latest_user_images(__messages__)
            await status("Editing image with Nano Banana 3..." if inputs else "Making image with Nano Banana 3...")
            if inputs:
                images = await image_edits(
                    request=__request__,
                    form_data=EditImageForm(prompt=prompt, image=inputs, model=self.valves.model_id),
                    user=user,
                    strict=True,
                )
            else:
                images = await image_generations(
                    request=__request__,
                    form_data=CreateImageForm(prompt=prompt, model=self.valves.model_id),
                    user=user,
                    strict=True,
                )
            files = [{"type": "image", **img} for img in images]
            if is_saved_chat_id(__chat_id__) and __message_id__ and images:
                saved = await Chats.add_message_files_by_id_and_message_id(__chat_id__, __message_id__, files)
                if saved is not None:
                    files = saved
            if __event_emitter__ and files:
                await __event_emitter__({"type": "chat:message:files", "data": {"files": files}})
            await status(f"Nano Banana 3 made {len(images)} image(s)", True)
            return json.dumps({"status": "success", "engine": "Nano Banana 3", "mode": "edit" if inputs else "new",
                               "message": "The image is already visible in chat.",
                               "images": [i.get("url") for i in images]})
        except Exception as e:  # noqa: BLE001
            await status("Nano Banana error: " + str(e)[:100], True)
            return json.dumps({"error": "Nano Banana 3 failed: " + str(e)[:400]})
