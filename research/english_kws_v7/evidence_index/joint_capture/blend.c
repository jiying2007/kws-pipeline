#include "blend.h"
#include <stdio.h>
#include <stdint.h>
static int16_t read_le(const unsigned char *b) {
    int32_t u=(int32_t)b[0]+256*(int32_t)b[1];
    return (int16_t)(u>=32768?u-65536:u);
}
int main(int argc,char **argv){
    if(argc!=3)return 2;
    FILE *in=fopen(argv[1],"rb"),*out=fopen(argv[2],"wb");
    if(!in||!out){if(in)fclose(in);if(out)fclose(out);return 3;}
    unsigned char a[4],b[2];size_t n;int rc=0;
    while((n=fread(a,1,4,in))!=0){
        if(n!=4){rc=4;break;}
        int16_t y=kws_blend_3_1(read_le(a),read_le(a+2));
        uint16_t u=(uint16_t)y;b[0]=(unsigned char)(u&255);b[1]=(unsigned char)(u>>8);
        if(fwrite(b,1,2,out)!=2){rc=5;break;}
    }
    if(ferror(in))rc=6;
    if(fclose(in)!=0)rc=6;
    if(fclose(out)!=0)rc=6;
    return rc;
}
