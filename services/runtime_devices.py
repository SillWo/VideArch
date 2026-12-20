"""Vulkan device discovery used by the Nemotron runtime."""

from __future__ import annotations

import ctypes
import ctypes.util
from typing import Any

class _VkPhysicalDevicePropertiesPrefix(ctypes.Structure):
    _fields_ = [
        ("apiVersion", ctypes.c_uint32),
        ("driverVersion", ctypes.c_uint32),
        ("vendorID", ctypes.c_uint32),
        ("deviceID", ctypes.c_uint32),
        ("deviceType", ctypes.c_uint32),
        ("deviceName", ctypes.c_char * 256),
    ]


def enumerate_vulkan_gpus() -> list[dict[str, Any]]:
    """Return Vulkan physical devices excluding CPU/software adapters."""
    library_name = ctypes.util.find_library("vulkan")
    candidates = [library_name] if library_name else []
    candidates += ["vulkan-1.dll", "libvulkan.so.1", "libvulkan.dylib"]
    library = None
    for candidate in candidates:
        try:
            if candidate:
                library = ctypes.CDLL(candidate)
                break
        except OSError:
            continue
    if library is None:
        return []
    try:
        create_instance = library.vkCreateInstance
        destroy_instance = library.vkDestroyInstance
        enumerate_devices = library.vkEnumeratePhysicalDevices
    except AttributeError:
        return []

    # Vulkan 1.0 structures. The application requests no extensions or layers.
    class AppInfo(ctypes.Structure):
        _fields_ = [("sType", ctypes.c_uint32), ("pNext", ctypes.c_void_p),
                    ("pApplicationName", ctypes.c_char_p), ("applicationVersion", ctypes.c_uint32),
                    ("pEngineName", ctypes.c_char_p), ("engineVersion", ctypes.c_uint32),
                    ("apiVersion", ctypes.c_uint32)]

    class InstanceCreateInfo(ctypes.Structure):
        _fields_ = [("sType", ctypes.c_uint32), ("pNext", ctypes.c_void_p), ("flags", ctypes.c_uint32),
                    ("pApplicationInfo", ctypes.POINTER(AppInfo)), ("enabledLayerCount", ctypes.c_uint32),
                    ("ppEnabledLayerNames", ctypes.POINTER(ctypes.c_char_p)),
                    ("enabledExtensionCount", ctypes.c_uint32),
                    ("ppEnabledExtensionNames", ctypes.POINTER(ctypes.c_char_p))]

    # Vulkan 1.1 exposes deviceUUID through vkGetPhysicalDeviceProperties2.
    info = AppInfo(0, None, b"Video Transcribe", 1, b"Video Transcribe", 1, (1 << 22) | (1 << 12))
    create = InstanceCreateInfo(1, None, 0, ctypes.pointer(info), 0, None, 0, None)
    instance = ctypes.c_void_p()
    create_instance.argtypes = [ctypes.POINTER(InstanceCreateInfo), ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    create_instance.restype = ctypes.c_int32
    if create_instance(ctypes.byref(create), None, ctypes.byref(instance)) != 0:
        return []
    try:
        enumerate_devices.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]
        enumerate_devices.restype = ctypes.c_int32
        count = ctypes.c_uint32()
        if enumerate_devices(instance, ctypes.byref(count), None) != 0 or count.value == 0:
            return []
        devices = (ctypes.c_void_p * count.value)()
        if enumerate_devices(instance, ctypes.byref(count), devices) != 0:
            return []
        get_properties = library.vkGetPhysicalDeviceProperties
        get_properties.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        get_properties.restype = None
        get_properties2 = getattr(library, "vkGetPhysicalDeviceProperties2", None)
        if get_properties2 is None:
            get_properties2 = getattr(library, "vkGetPhysicalDeviceProperties2KHR", None)
        if get_properties2 is not None:
            class DeviceIdProperties(ctypes.Structure):
                _fields_ = [
                    ("sType", ctypes.c_uint32), ("pNext", ctypes.c_void_p),
                    ("deviceUUID", ctypes.c_uint8 * 16), ("driverUUID", ctypes.c_uint8 * 16),
                    ("deviceLUID", ctypes.c_uint8 * 8), ("deviceNodeMask", ctypes.c_uint32),
                    ("deviceLUIDValid", ctypes.c_uint32),
                ]

            class PhysicalDeviceProperties2Buffer(ctypes.Structure):
                _fields_ = [("sType", ctypes.c_uint32), ("pNext", ctypes.c_void_p),
                            ("properties", ctypes.c_uint8 * 1024)]

            get_properties2.argtypes = [ctypes.c_void_p, ctypes.POINTER(PhysicalDeviceProperties2Buffer)]
            get_properties2.restype = None
        else:
            DeviceIdProperties = None
            PhysicalDeviceProperties2Buffer = None
        found = []
        for physical_index, device in enumerate(devices[:count.value]):
            raw = ctypes.create_string_buffer(1024)
            get_properties(device, raw)
            props = ctypes.cast(raw, ctypes.POINTER(_VkPhysicalDevicePropertiesPrefix)).contents
            # Device type 4 is CPU (lavapipe/software). Prefer discrete and integrated GPUs.
            if props.deviceType == 4:
                continue
            name = props.deviceName.split(b"\0", 1)[0].decode("utf-8", "replace") or "Vulkan GPU"
            entry = {"name": name, "type": props.deviceType, "vendorId": props.vendorID,
                     "deviceId": props.deviceID, "deviceIndex": physical_index,
                     "runtimeIndex": len(found)}
            if get_properties2 is not None:
                identity = DeviceIdProperties(1000071004, None)
                properties2 = PhysicalDeviceProperties2Buffer(1000059001, ctypes.cast(ctypes.pointer(identity), ctypes.c_void_p))
                get_properties2(device, ctypes.byref(properties2))
                device_uuid = bytes(identity.deviceUUID)
                if any(device_uuid):
                    entry["deviceUUID"] = device_uuid.hex()
            found.append(entry)
        return found
    finally:
        destroy_instance.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        destroy_instance(instance, None)
