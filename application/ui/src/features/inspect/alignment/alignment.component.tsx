// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { useState } from 'react';

import { $api } from '@anomalib-studio/api';
import { useProjectIdentifier } from '@anomalib-studio/hooks';
import { toast } from '@anomalib-studio/toast';
import {
    Button,
    Content,
    Divider,
    FileTrigger,
    Flex,
    Heading,
    InlineAlert,
    Loading,
    NumberField,
    Switch,
    Text,
    View,
} from '@geti-ui/ui';
import { useQueryState } from 'nuqs';
import type { SchemaAlignmentPreview } from 'src/api/openapi-spec';

import { getThumbnailUrl } from '../utils';

const CAD_EXTENSIONS = ['.stl', '.obj', '.ply', '.off', '.glb'];
const SELECTED = 'var(--spectrum-global-color-blue-500)';

const showError = (error: unknown) => {
    const detail = (error as { detail?: unknown } | undefined)?.detail;
    toast({ type: 'error', message: typeof detail === 'string' ? detail : 'The alignment request failed.' });
};

const PreviewImages = ({ preview }: { preview: SchemaAlignmentPreview }) => {
    const status =
        preview.status === 'aligned'
            ? `Aligned, edge score ${preview.score?.toFixed(2)}`
            : preview.status === 'not_inspected'
              ? `Not aligned well enough: edge score ${preview.score?.toFixed(2)}`
              : 'No part found';

    return (
        <Flex direction={'column'} gap={'size-100'}>
            <Text>{status}</Text>
            <Flex gap={'size-100'} wrap>
                {preview.overlay && (
                    <img
                        alt='The part with the fitted CAD'
                        src={`data:image/png;base64,${preview.overlay}`}
                        style={{ maxWidth: '100%', maxHeight: '16rem' }}
                    />
                )}
                {preview.aligned && (
                    <img
                        alt='Aligned view'
                        src={`data:image/png;base64,${preview.aligned}`}
                        style={{ maxWidth: '100%', maxHeight: '16rem' }}
                    />
                )}
            </Flex>
        </Flex>
    );
};

/** A project's alignment of parts with their CAD: each image is redrawn from a standard camera for the model. */
export const Alignment = () => {
    const { projectId } = useProjectIdentifier();
    const [datasetSelection] = useQueryState('selectedMediaItemId');
    const [selectedMediaItemId, setSelectedMediaItemId] = useState<string | null>(datasetSelection);
    const [preview, setPreview] = useState<SchemaAlignmentPreview | null>(null);

    const path = { params: { path: { project_id: projectId } } };
    const { data: settings, isLoading } = $api.useQuery('get', '/api/projects/{project_id}/alignment', path);
    const { data: images } = $api.useQuery('get', '/api/projects/{project_id}/images', {
        params: { path: { project_id: projectId }, query: { limit: 50, offset: 0 } },
    });

    const update = $api.useMutation('patch', '/api/projects/{project_id}/alignment', {
        onError: showError,
        meta: { invalidates: [['get', '/api/projects/{project_id}/alignment', path]] },
    });
    const uploadCad = $api.useMutation('put', '/api/projects/{project_id}/alignment/cad', {
        onError: showError,
        onSuccess: () => setPreview(null),
        meta: { invalidates: [['get', '/api/projects/{project_id}/alignment', path]] },
    });
    const reference = $api.useMutation('post', '/api/projects/{project_id}/alignment:reference', {
        onError: showError,
        onSuccess: (result) => setPreview(result),
        meta: { invalidates: [['get', '/api/projects/{project_id}/alignment', path]] },
    });
    const check = $api.useMutation('get', '/api/projects/{project_id}/images/{media_id}/alignment', {
        onError: showError,
        onSuccess: (result) => setPreview(result),
    });

    if (isLoading || settings === undefined) {
        return <Loading mode={'inline'} />;
    }

    const patch = (body: Parameters<typeof update.mutate>[0]['body']) => update.mutate({ ...path, body });

    const handleCad = (files: FileList | null) => {
        const file = files?.[0];
        if (!file) return;
        const formData = new FormData();
        formData.append('file', file);
        uploadCad.mutate({ ...path, body: formData as never });
    };

    const missing = [
        !settings.cad_filename && 'upload the CAD',
        !settings.focal_length && "set the camera's focal length",
        !settings.guess && 'choose a reference image',
    ].filter(Boolean);
    const isBusy = reference.isPending || check.isPending;

    return (
        <Flex direction={'column'} gap={'size-200'} height={'100%'} UNSAFE_style={{ overflowY: 'auto' }}>
            <Heading margin={0}>Alignment</Heading>
            <Text>
                Each image is redrawn from a standard camera using the part&apos;s CAD, so that the model only sees the
                part, always in the same pose. It applies to models trained after it is turned on.
            </Text>

            <Switch isSelected={settings.enabled} onChange={(enabled) => patch({ enabled })}>
                Align parts with their CAD
            </Switch>

            {settings.enabled && missing.length > 0 && (
                <InlineAlert variant={'notice'}>
                    <Heading>Not ready</Heading>
                    <Content>To align images, {missing.join(', ')}.</Content>
                </InlineAlert>
            )}

            <Divider size={'S'} />
            <Flex direction={'column'} gap={'size-100'}>
                <Text>CAD: {settings.cad_filename ?? 'none'} (a mesh in millimetres)</Text>
                <FileTrigger acceptedFileTypes={CAD_EXTENSIONS} onSelect={handleCad}>
                    <Button variant={'secondary'} isPending={uploadCad.isPending}>
                        Upload CAD
                    </Button>
                </FileTrigger>
            </Flex>

            <Flex gap={'size-200'} wrap>
                <NumberField
                    label={'Focal length (pixels)'}
                    value={settings.focal_length ?? NaN}
                    minValue={1}
                    onChange={(focal_length) => !Number.isNaN(focal_length) && patch({ focal_length })}
                />
                <NumberField
                    label={'At image height (lines)'}
                    value={settings.focal_height}
                    minValue={1}
                    step={1}
                    onChange={(focal_height) => !Number.isNaN(focal_height) && patch({ focal_height })}
                />
            </Flex>

            <Divider size={'S'} />
            <Flex direction={'column'} gap={'size-100'}>
                <Text>
                    Reference: a good part, placed as parts will be. Its pose becomes the guess of how parts appear.
                    {settings.guess
                        ? ` Set, the part ${Math.round(settings.guess.distance)} mm from the camera.`
                        : ' Not set.'}
                </Text>
                <Flex gap={'size-100'} wrap>
                    <Button
                        variant={'secondary'}
                        isDisabled={!selectedMediaItemId || !settings.cad_filename || !settings.focal_length || isBusy}
                        isPending={reference.isPending}
                        onPress={() =>
                            selectedMediaItemId &&
                            reference.mutate({ ...path, body: { media_id: selectedMediaItemId } })
                        }
                    >
                        Use the selected image as reference
                    </Button>
                    <Button
                        variant={'secondary'}
                        isDisabled={!selectedMediaItemId || !settings.guess || isBusy}
                        isPending={check.isPending}
                        onPress={() =>
                            selectedMediaItemId &&
                            check.mutate({
                                params: { path: { project_id: projectId, media_id: selectedMediaItemId } },
                            })
                        }
                    >
                        Check the selected image
                    </Button>
                </Flex>
                <Text>{selectedMediaItemId ? 'Selected image:' : 'Select an image:'}</Text>
                <Flex gap={'size-50'} wrap>
                    {images?.media.map((media, index) => (
                        <button
                            key={media.id}
                            type='button'
                            aria-label={`Image ${index + 1}${media.is_anomalous ? ', anomalous' : ''}`}
                            aria-pressed={media.id === selectedMediaItemId}
                            onClick={() => setSelectedMediaItemId(media.id ?? null)}
                            style={{
                                padding: 0,
                                cursor: 'pointer',
                                border: `2px solid ${media.id === selectedMediaItemId ? SELECTED : 'transparent'}`,
                                background: 'none',
                            }}
                        >
                            <img
                                src={getThumbnailUrl(media)}
                                alt=''
                                width={56}
                                height={42}
                                style={{ objectFit: 'cover' }}
                            />
                        </button>
                    ))}
                </Flex>
            </Flex>

            {settings.guess && (
                <Flex gap={'size-200'} wrap alignItems={'end'}>
                    <Switch isSelected={settings.guess.upside_down} onChange={(upside_down) => patch({ upside_down })}>
                        Parts may arrive upside down
                    </Switch>
                    <NumberField
                        label={'Tolerance (degrees)'}
                        value={settings.guess.tolerance}
                        minValue={1}
                        maxValue={90}
                        onChange={(tolerance) => !Number.isNaN(tolerance) && patch({ tolerance })}
                    />
                </Flex>
            )}

            {preview && (
                <View>
                    <Divider size={'S'} marginBottom={'size-100'} />
                    <PreviewImages preview={preview} />
                </View>
            )}
        </Flex>
    );
};
