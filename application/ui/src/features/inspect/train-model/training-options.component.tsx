// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { Flex, NumberField, Switch, Text } from '@geti-ui/ui';

import { useMediaCount } from '../dataset/hooks/use-media-count.hook';

export interface TrainingOptionsValue {
    max_epochs: number;
    early_stopping: boolean;
    keep_best_weights: boolean;
}

export const DEFAULT_TRAINING_OPTIONS: TrainingOptionsValue = {
    max_epochs: 200,
    early_stopping: true,
    keep_best_weights: false,
};

/**
 * Only a tenth of the normal images and half of the anomalous ones are used for validation. With fewer images than
 * this, differences between the validation scores of epochs are mostly luck.
 */
export const LARGE_DATASET_NORMAL_IMAGES = 200;
export const LARGE_DATASET_ANOMALOUS_IMAGES = 50;

interface TrainingOptionsProps {
    options: TrainingOptionsValue;
    onOptionsChange: (options: TrainingOptionsValue) => void;
}

const useBestWeightsRecommendation = () => {
    const normalCount = useMediaCount(false);
    const anomalousCount = useMediaCount(true);

    if (normalCount === undefined || anomalousCount === undefined) {
        return undefined;
    }

    const isLargeDataset =
        normalCount >= LARGE_DATASET_NORMAL_IMAGES && anomalousCount >= LARGE_DATASET_ANOMALOUS_IMAGES;

    return `Yours has ${normalCount} and ${anomalousCount}: ${isLargeDataset ? 'recommended' : 'keep it off'}.`;
};

export const TrainingOptions = ({ options, onOptionsChange }: TrainingOptionsProps) => {
    const bestWeightsRecommendation = useBestWeightsRecommendation();

    return (
        <Flex direction='column' gap='size-150'>
            <NumberField
                label='Maximum epochs'
                minValue={1}
                maxValue={10000}
                step={1}
                value={options.max_epochs}
                onChange={(max_epochs) => {
                    if (!Number.isNaN(max_epochs)) {
                        onOptionsChange({ ...options, max_epochs });
                    }
                }}
            />

            <Flex direction='column'>
                <Switch
                    isEmphasized
                    isSelected={options.early_stopping}
                    onChange={(early_stopping) => onOptionsChange({ ...options, early_stopping })}
                >
                    Stop early when validation stops improving
                </Switch>
                <Text>
                    Turn it off for Dinomaly and Dinomaly2: stopping early skips the end of their learning rate
                    schedule. Training then lasts for the maximum number of epochs.
                </Text>
            </Flex>

            <Flex direction='column'>
                <Switch
                    isEmphasized
                    isSelected={options.keep_best_weights}
                    onChange={(keep_best_weights) => onOptionsChange({ ...options, keep_best_weights })}
                >
                    Keep the best weights
                </Switch>
                <Text>
                    Keeps the epoch with the best validation score instead of the last one. Recommended for large
                    datasets only, with at least {LARGE_DATASET_NORMAL_IMAGES} normal and{' '}
                    {LARGE_DATASET_ANOMALOUS_IMAGES} anomalous images: with fewer, the best score is mostly luck.{' '}
                    {bestWeightsRecommendation}
                </Text>
            </Flex>

            <Text>Models such as PatchCore and PaDiM train for a single epoch: these options do not affect them.</Text>
        </Flex>
    );
};
