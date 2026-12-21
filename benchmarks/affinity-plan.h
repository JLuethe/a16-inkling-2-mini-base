// One state per layer and conversation. Only the scheduler thread accesses it.
// Return slot indexes. Workers keep the model's original input/output offsets.
#pragma once
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
typedef struct {
    uint8_t history[5][8], count[128], last[8];
    unsigned pos, used;
} affinity_state;

static inline bool affinity_plan(affinity_state *s,const int32_t ids[8],int32_t order[8],int threshold){
    if(threshold<1 || threshold>5)return false;
    int previous[8];
    for(int j=0;j<8;j++){
        if(ids[j]<0 || ids[j]>=128)return false;
        for(int k=0;k<j;k++)if(ids[k]==ids[j])return false;
        previous[j]=-1;
        if(s->used)for(int k=0;k<8;k++)if(s->last[k]==ids[j])previous[j]=k;
    }
    unsigned occupied=0,assigned=0;
    for(int j=0;j<8;j++){
        int k=previous[j];
        if(k>=0 && s->count[ids[j]]>=threshold){
            order[k]=j;
            occupied|=1u<<k;
            assigned|=1u<<j;
        }
    }
    for(int j=0;j<8;j++)if(!(assigned&(1u<<j))){
        int k=__builtin_ctz((~occupied)&255u);
        order[k]=j;
        occupied|=1u<<k;
    }
    for(int j=0;j<8;j++){
        s->last[j]=ids[order[j]];
        if(s->used==5)s->count[s->history[s->pos][j]]--;
        s->history[s->pos][j]=ids[j];
        s->count[ids[j]]++;
    }
    if(s->used<5)s->used++;
    s->pos=(s->pos+1)%5;
    return true;
}

// Preserve immediate repeats first. Give returning experts a second chance
// at their old slot before assigning new experts. Zero denotes no history.
typedef struct {
    uint8_t slot_plus_one[128];
    uint8_t last[8];
    bool used;
} return_state;

static inline bool return_plan(return_state *s,const int32_t ids[8],int32_t order[8]){
    unsigned occupied=0, assigned=0;
    for(int j=0;j<8;j++){
        if(ids[j]<0 || ids[j]>=128)return false;
        for(int k=0;k<j;k++)if(ids[k]==ids[j])return false;
    }
    for(int pass=0;pass<2;pass++) for(int j=0;j<8;j++){
        const int k=s->slot_plus_one[ids[j]]-1;
        if(k<0 || (occupied&(1u<<k)))continue;
        if(!pass && (!s->used || s->last[k]!=ids[j]))continue;
        order[k]=j;
        occupied|=1u<<k;
        assigned|=1u<<j;
    }
    for(int j=0;j<8;j++)if(!(assigned&(1u<<j))){
        int k=__builtin_ctz((~occupied)&255u);
        order[k]=j;
        occupied|=1u<<k;
    }
    for(int k=0;k<8;k++){
        s->last[k]=ids[order[k]];
        s->slot_plus_one[s->last[k]]=k+1;
    }
    s->used=true;
    return true;
}
