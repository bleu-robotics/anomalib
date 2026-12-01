import { UsbCameraSourceConfig } from '../util';

export const DEFAULT_RESOLUTION = 'default';

export const getUsbCameraInitialConfig = (projectId: string): UsbCameraSourceConfig => ({
    id: '',
    name: '',
    device_id: 0,
    project_id: projectId,
    source_type: 'usb_camera',
});

export const formatResolution = ({ width, height }: Pick<UsbCameraSourceConfig, 'width' | 'height'>): string =>
    width && height ? `${width}x${height}` : DEFAULT_RESOLUTION;

// The form is reset after it is submitted: the settings are mounted again to show the submitted values
export const usbCameraSettingsKey = (config: UsbCameraSourceConfig): string =>
    [formatResolution(config), config.exposure_ms, config.gain, config.white_balance].join();

const parseResolution = (resolution: FormDataEntryValue | null) => {
    const match = /^(\d+)x(\d+)$/.exec(String(resolution));

    return match ? { width: Number(match[1]), height: Number(match[2]) } : { width: null, height: null };
};

// Fields of automatic settings are not part of the form. They are sent as null, to clear the values saved before.
const parseOptionalNumber = (value: FormDataEntryValue | null): number | null =>
    value === null || value === '' ? null : Number(value);

export const usbCameraBodyFormatter = (formData: FormData): UsbCameraSourceConfig => ({
    id: String(formData.get('id')),
    name: String(formData.get('name')),
    source_type: 'usb_camera',
    project_id: String(formData.get('project_id')),
    device_id: Number(formData.get('device_id')),
    ...parseResolution(formData.get('resolution')),
    exposure_ms: parseOptionalNumber(formData.get('exposure_ms')),
    gain: parseOptionalNumber(formData.get('gain')),
    white_balance: parseOptionalNumber(formData.get('white_balance')),
});
