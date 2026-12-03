import { Flex, Text } from '@geti-ui/ui';
import { clsx } from 'clsx';

import styles from './inference-result.module.scss';

interface LabelProps {
    label: string;
    score: number;
}

export const LabelScore = ({ label, score }: LabelProps) => {
    const formatter = new Intl.NumberFormat('en-US', {
        maximumFractionDigits: 0,
        style: 'percent',
    });

    return (
        <Flex
            UNSAFE_className={clsx(styles.label, {
                [styles.labelNormal]: label.toLowerCase() === 'normal',
                [styles.labelAnomalous]: label.toLowerCase() === 'anomalous',
            })}
            gap={'size-50'}
        >
            <Text>{label}</Text>
            {/* a part that could not be aligned with its CAD has no score */}
            {label.toLowerCase() !== 'not inspected' && <Text>{formatter.format(score)}</Text>}
        </Flex>
    );
};
